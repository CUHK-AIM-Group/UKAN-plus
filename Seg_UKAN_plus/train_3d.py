"""Training script for 3D U-KAN++ on volumetric medical image segmentation.

With --use_usg the segmentation network is trained jointly with the USG
generation branch (GenDecoder3D on the shared encoder): in each iteration the
generation branch receives a noise-corrupted version of the same patch and
predicts the added noise, and the two losses are combined as
L_seg + lambda(t) * L_gen with the dynamic loss balancing of usg_train.py.
model.pth holds the segmentation network used at inference.

Checkpoint selection uses an inner validation subset of the training cases,
or the final epoch when --checkpoint_selection final_epoch is given. The
reported evaluation split is never used for checkpoint selection.
"""

import argparse
import os
import random
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import yaml
from torch.optim import lr_scheduler
from tqdm import tqdm
from tensorboardX import SummaryWriter

from archs_3d import UKANPP3D, GenDecoder3D, USGModel3D
from dataset_3d import get_dataset
from sliding_window import sliding_window_inference
from usg_train import SimpleDDPM, dynamic_lambda, frozen_bn_stats
from utils import AverageMeter


# Dataset configs
DATASET_CONFIGS = {
    'synapse': {'num_classes': 9, 'input_channels': 1, 'crop_size': (96, 96, 96)},
    'acdc':    {'num_classes': 4, 'input_channels': 1, 'crop_size': (16, 96, 96)},
    'brats2021': {'num_classes': 4, 'input_channels': 4, 'crop_size': (96, 96, 96)},
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default=None, help='experiment name')
    parser.add_argument('--dataset', default='synapse', choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument('--data_dir', required=True, help='path to dataset root')
    parser.add_argument('--output_dir', default='outputs_3d')
    parser.add_argument('--epochs', default=1000, type=int)
    parser.add_argument('-b', '--batch_size', default=2, type=int)
    parser.add_argument('--dataseed', default=2981, type=int)

    # Model
    parser.add_argument('--embed_dims', default='64,128,256', type=str)
    parser.add_argument('--grid_sizes', default='3,5,10', type=str)
    parser.add_argument('--fusion_type', default='softmax', choices=['softmax', 'concat', 'sum'])
    parser.add_argument('--no_kan', action='store_true')
    parser.add_argument('--use_stag', action='store_true', help='enable STAG in the decoder')
    parser.add_argument('--stag_stages', default='dec', type=str,
                        choices=['all', 'dec', 'dec1', 'dec2', 'dec12', 'none'])
    parser.add_argument('--stag_alpha', default=0.5, type=float)
    parser.add_argument('--stag_norm', default='minmax', type=str,
                        choices=['minmax', 'sigmoid', 'none'])

    # USG joint segmentation-generation training
    parser.add_argument('--use_usg', action='store_true',
                        help='train jointly with the generation branch on the shared encoder')
    parser.add_argument('--lambda_0', default=1.0, type=float,
                        help='base generation-loss coefficient of the dynamic lambda')
    parser.add_argument('--gamma', default=0.5, type=float,
                        help='loss-ratio sensitivity of the dynamic lambda')
    parser.add_argument('--T', default=1000, type=int, help='diffusion timesteps')
    parser.add_argument('--gen_size', default=64, type=int,
                        help='each axis of the generation input is resized to at most gen_size')

    # Crop size override
    parser.add_argument('--crop_size', default=None, type=str,
                        help='D,H,W crop size (e.g. "96,96,96")')

    # Optimizer
    parser.add_argument('--optimizer', default='SGD', choices=['SGD', 'Adam'])
    parser.add_argument('--momentum', default=0.99, type=float)
    parser.add_argument('--lr', default=1e-2, type=float)
    parser.add_argument('--kan_lr', default=1e-2, type=float)
    parser.add_argument('--weight_decay', default=1e-4, type=float)
    parser.add_argument('--kan_weight_decay', default=1e-4, type=float)

    # Scheduler
    parser.add_argument('--scheduler', default='poly',
                        choices=['poly', 'CosineAnnealingLR', 'ReduceLROnPlateau'])
    parser.add_argument('--poly_power', default=0.9, type=float)
    parser.add_argument('--min_lr', default=1e-6, type=float)

    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--early_stopping', default=-1, type=int)

    # Epoch length and validation
    parser.add_argument('--val_fraction', default=0.1, type=float,
                        help='fraction of training cases held out for inner validation')
    parser.add_argument('--checkpoint_selection', default='inner_val',
                        choices=['inner_val', 'final_epoch'],
                        help='select the best inner-validation checkpoint or the final epoch')
    parser.add_argument('--iters_per_epoch', default=0, type=int,
                        help='training iterations per epoch (0: one pass over the training set)')
    parser.add_argument('--val_interval', default=1, type=int, help='validate every N epochs')
    parser.add_argument('--sw_overlap', default=0.5, type=float,
                        help='overlap of sliding-window validation (window = crop size)')
    parser.add_argument('--sw_batch_size', default=2, type=int)

    return parser.parse_args()


def dice_score(pred, target, num_classes, ignore_bg=True):
    """Compute per-class Dice score."""
    dices = []
    start = 1 if ignore_bg else 0
    for c in range(start, num_classes):
        p = (pred == c).float()
        t = (target == c).float()
        inter = (p * t).sum()
        union = p.sum() + t.sum()
        if union == 0:
            dices.append(1.0)
        else:
            dices.append((2.0 * inter / union).item())
    return dices


class DiceCELoss(nn.Module):
    """Combined Dice + Cross-Entropy loss for multi-class segmentation."""
    def __init__(self, num_classes, weight_ce=1.0, weight_dice=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.ce = nn.CrossEntropyLoss()
        self.weight_ce = weight_ce
        self.weight_dice = weight_dice

    def forward(self, pred, target):
        # pred: (B, C, D, H, W), target: (B, D, H, W)
        ce_loss = self.ce(pred, target)

        # Soft dice
        pred_soft = torch.softmax(pred, dim=1)
        dice_loss = 0
        count = 0
        for c in range(1, self.num_classes):  # skip background
            p = pred_soft[:, c]
            t = (target == c).float()
            inter = (p * t).sum()
            union = p.sum() + t.sum()
            if union > 0:
                dice_loss += 1.0 - 2.0 * inter / union
                count += 1
        if count > 0:
            dice_loss = dice_loss / count

        return self.weight_ce * ce_loss + self.weight_dice * dice_loss


def to_gen_space(image, size):
    """Normalized patch -> x_0 in [-1, 1] (per-sample, per-channel min-max), with each
    axis resized to at most `size`, and the (lo, scale) that map it back."""
    image = F.interpolate(image, size=[min(s, size) for s in image.shape[2:]],
                          mode='trilinear', align_corners=False)
    lo = image.amin(dim=(2, 3, 4), keepdim=True)
    scale = (image.amax(dim=(2, 3, 4), keepdim=True) - lo).clamp_min(1e-6)
    return (image - lo) / scale * 2 - 1, lo, scale


def train_epoch(train_loader, model, criterion, optimizer, num_classes, usg=None):
    model.train()
    keys = ['loss', 'dice'] + (['seg_loss', 'gen_loss', 'lambda_gen'] if usg else [])
    meters = {k: AverageMeter() for k in keys}

    pbar = tqdm(total=len(train_loader), desc='Train')
    for image, label, _ in train_loader:
        image = image.cuda()
        label = label.cuda()

        output = model(image)
        loss = criterion(output, label)

        if usg:
            ddpm = usg['ddpm']
            x_0, lo, scale = to_gen_space(image, usg['gen_size'])
            t = torch.randint(0, ddpm.T, (image.shape[0],), device=image.device)
            x_t, noise = ddpm.q_sample(x_0, t)
            # The shared encoder keeps the BatchNorm statistics of the segmentation
            # inputs, which are used at evaluation time.
            with frozen_bn_stats(model.seg_model):
                noise_pred = model((x_t + 1) / 2 * scale + lo, mode='gen', t=t, x_t=x_t)
            gen_loss = F.mse_loss(noise_pred, noise)
            lam = dynamic_lambda(loss.item(), gen_loss.item(), usg['lambda_0'], usg['gamma'])
            meters['seg_loss'].update(loss.item(), image.size(0))
            meters['gen_loss'].update(gen_loss.item(), image.size(0))
            meters['lambda_gen'].update(lam, image.size(0))
            loss = loss + lam * gen_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        pred = output.argmax(dim=1)
        batch_dice = np.mean(dice_score(pred, label, num_classes))

        meters['loss'].update(loss.item(), image.size(0))
        meters['dice'].update(batch_dice, image.size(0))

        pbar.set_postfix(loss=f"{meters['loss'].avg:.4f}", dice=f"{meters['dice'].avg:.4f}")
        pbar.update(1)
    pbar.close()
    return OrderedDict((k, m.avg) for k, m in meters.items())


def validate_epoch(val_loader, model, criterion, num_classes, window, overlap, sw_batch_size):
    model.eval()
    meters = {'loss': AverageMeter(), 'dice': AverageMeter()}
    per_class_dice = [AverageMeter() for _ in range(num_classes - 1)]

    with torch.no_grad():
        pbar = tqdm(total=len(val_loader), desc='Val')
        for image, label, _ in val_loader:
            image = image.cuda()
            label = label.cuda()

            output = sliding_window_inference(image, model, window, overlap, sw_batch_size)
            loss = criterion(output, label)

            pred = output.argmax(dim=1)
            class_dices = dice_score(pred, label, num_classes)
            batch_dice = np.mean(class_dices)

            meters['loss'].update(loss.item(), image.size(0))
            meters['dice'].update(batch_dice, image.size(0))
            for i, d in enumerate(class_dices):
                per_class_dice[i].update(d, image.size(0))

            pbar.set_postfix(loss=f"{meters['loss'].avg:.4f}", dice=f"{meters['dice'].avg:.4f}")
            pbar.update(1)
        pbar.close()

    result = OrderedDict(loss=meters['loss'].avg, dice=meters['dice'].avg)
    for i, m in enumerate(per_class_dice):
        result[f'dice_c{i+1}'] = m.avg
    return result


def seed_torch(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def split_train_cases(dataset, val_fraction, seed):
    """Deterministically split training case indices into fit and inner-validation sets."""
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    n_val = max(1, min(len(indices) - 1, int(round(len(indices) * val_fraction))))
    val_indices = sorted(indices[:n_val])
    fit_indices = sorted(indices[n_val:])
    return fit_indices, val_indices


def main():
    config = vars(parse_args())
    seed_torch(config['dataseed'])

    ds_cfg = DATASET_CONFIGS[config['dataset']]
    num_classes = ds_cfg['num_classes']
    input_channels = ds_cfg['input_channels']

    crop_size = tuple(int(x) for x in config['crop_size'].split(',')) if config['crop_size'] \
        else ds_cfg['crop_size']

    exp_name = config['name'] or f"{config['dataset']}_ukanpp3d_seed{config['dataseed']}"
    out_path = os.path.join(config['output_dir'], exp_name)
    os.makedirs(out_path, exist_ok=True)

    writer = SummaryWriter(out_path)

    print('-' * 40)
    for k, v in config.items():
        print(f'{k}: {v}')
    print(f'crop_size: {crop_size}')
    print(f'num_classes: {num_classes}, input_channels: {input_channels}')
    print('-' * 40)

    # Model
    embed_dims = [int(x) for x in config['embed_dims'].split(',')]
    grid_sizes = [int(x) for x in config['grid_sizes'].split(',')]

    seg_model = UKANPP3D(
        num_classes=num_classes, input_channels=input_channels,
        embed_dims=embed_dims, grid_sizes=grid_sizes,
        fusion_type=config['fusion_type'], no_kan=config['no_kan'],
        use_stag=config['use_stag'], stag_stages=config['stag_stages'],
        stag_alpha=config['stag_alpha'], stag_norm=config['stag_norm'],
    )
    usg = None
    if config['use_usg']:
        gen_decoder = GenDecoder3D(
            in_channels=input_channels, embed_dims=embed_dims, grid_sizes=grid_sizes,
            fusion_type=config['fusion_type'], no_kan=config['no_kan'], T=config['T'])
        model = USGModel3D(seg_model, gen_decoder).cuda()
        usg = dict(ddpm=SimpleDDPM(T=config['T'], device='cuda'), gen_size=config['gen_size'],
                   lambda_0=config['lambda_0'], gamma=config['gamma'])
    else:
        model = seg_model.cuda()

    # Param groups: higher LR for KAN layers
    param_groups = []
    for name, param in model.named_parameters():
        if 'layer' in name.lower() and 'fc' in name.lower():
            param_groups.append({'params': param, 'lr': config['kan_lr'],
                                 'weight_decay': config['kan_weight_decay']})
        else:
            param_groups.append({'params': param, 'lr': config['lr'],
                                 'weight_decay': config['weight_decay']})

    if config['optimizer'] == 'SGD':
        optimizer = optim.SGD(param_groups, lr=config['lr'], momentum=config['momentum'])
    else:
        optimizer = optim.Adam(param_groups)
    criterion = DiceCELoss(num_classes).cuda()

    if config['scheduler'] == 'poly':
        scheduler = lr_scheduler.LambdaLR(
            optimizer, lambda epoch: (1 - epoch / config['epochs']) ** config['poly_power'])
    elif config['scheduler'] == 'CosineAnnealingLR':
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'],
                                                    eta_min=config['min_lr'])
    else:
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=20,
                                                    min_lr=config['min_lr'])

    # Data
    fit_dataset = get_dataset(config['dataset'], config['data_dir'],
                              split='train', crop_size=crop_size, augment=True)
    fit_indices, val_indices = split_train_cases(fit_dataset, config['val_fraction'],
                                                  config['dataseed'])
    inner_val = get_dataset(config['dataset'], config['data_dir'],
                            split='train', crop_size=crop_size, augment=False)
    fit_subset = torch.utils.data.Subset(fit_dataset, fit_indices)
    val_dataset = torch.utils.data.Subset(inner_val, val_indices)
    config['inner_val_cases'] = [inner_val.sample_list[i] for i in val_indices]
    with open(os.path.join(out_path, 'config.yml'), 'w') as f:
        yaml.dump(config, f)

    sampler = None
    if config['iters_per_epoch'] > 0:
        sampler = torch.utils.data.RandomSampler(
            fit_subset, replacement=True,
            num_samples=config['iters_per_epoch'] * config['batch_size'])
    train_loader = torch.utils.data.DataLoader(
        fit_subset, batch_size=config['batch_size'], shuffle=sampler is None, sampler=sampler,
        num_workers=config['num_workers'], drop_last=True, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=1, shuffle=False,
        num_workers=config['num_workers'], pin_memory=True)

    # Training loop
    log_cols = ['epoch', 'lr', 'loss', 'dice', 'val_loss', 'val_dice']
    if usg:
        log_cols[4:4] = ['seg_loss', 'gen_loss', 'lambda_gen']
    log = OrderedDict([(c, []) for c in log_cols])

    best_dice = 0
    trigger = 0

    for epoch in range(config['epochs']):
        print(f'\nEpoch [{epoch}/{config["epochs"]}]')

        train_log = train_epoch(train_loader, model, criterion, optimizer, num_classes, usg)
        validate = config['checkpoint_selection'] == 'inner_val' and (
            (epoch + 1) % config['val_interval'] == 0 or epoch + 1 == config['epochs'])
        val_log = validate_epoch(val_loader, seg_model, criterion, num_classes, crop_size,
                                 config['sw_overlap'], config['sw_batch_size']) if validate else None

        if config['scheduler'] == 'ReduceLROnPlateau':
            if val_log is not None:
                scheduler.step(val_log['loss'])
        else:
            scheduler.step()

        val_loss = val_log['loss'] if val_log is not None else float('nan')
        val_dice = val_log['dice'] if val_log is not None else float('nan')
        print(f"loss {train_log['loss']:.4f} - dice {train_log['dice']:.4f} "
              f"- val_loss {val_loss:.4f} - val_dice {val_dice:.4f}")

        log['epoch'].append(epoch)
        log['lr'].append(optimizer.param_groups[0]['lr'])
        for k in ('loss', 'dice', 'seg_loss', 'gen_loss', 'lambda_gen'):
            if k in log:
                log[k].append(train_log[k])
        log['val_loss'].append(val_loss)
        log['val_dice'].append(val_dice)

        pd.DataFrame(log).to_csv(os.path.join(out_path, 'log.csv'), index=False)

        writer.add_scalar('train/loss', train_log['loss'], epoch)
        writer.add_scalar('train/dice', train_log['dice'], epoch)
        if val_log is not None:
            writer.add_scalar('val/loss', val_loss, epoch)
            writer.add_scalar('val/dice', val_dice, epoch)

        save_checkpoint = (val_log is not None and val_log['dice'] > best_dice) or (
            config['checkpoint_selection'] == 'final_epoch' and epoch + 1 == config['epochs'])
        if save_checkpoint:
            torch.save(seg_model.state_dict(), os.path.join(out_path, 'model.pth'))
            if usg:
                torch.save(model.state_dict(), os.path.join(out_path, 'model_usg.pth'))
            if val_log is not None:
                best_dice = val_log['dice']
                print(f"=> saved best inner-val model (Dice: {best_dice:.4f})")
                per_class = {k: v for k, v in val_log.items() if k.startswith('dice_c')}
                if per_class:
                    print(f"   Per-class: {per_class}")
            else:
                print('=> saved final-epoch model')
            trigger = 0
        else:
            trigger += 1

        if config['early_stopping'] >= 0 and trigger >= config['early_stopping']:
            print("=> early stopping")
            break

        torch.cuda.empty_cache()

    writer.close()
    print(f'\nBest val Dice: {best_dice:.4f}')


if __name__ == '__main__':
    main()
