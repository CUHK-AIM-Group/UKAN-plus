"""Sliding-window evaluation of 3D checkpoints from train_3d.py (Tables II-IV).

Whole volumes are segmented with sliding windows (window = training crop
size, 50% overlap by default). Synapse reports per-organ Dice and HD95, ACDC
per-structure Dice and BraTS ET/TC/WT Dice; averages weight all classes or
regions equally.

Per-case conventions for Synapse and ACDC: both masks non-empty, Dice and HD95
are computed as usual. Both empty: Dice 1, HD95 0. Exactly one empty: Dice 0,
and HD95 is undefined and left out of the average. BraTS Dice uses the
smoothed Dice of eval_brats_perclass.py (both empty: 1). The number of
case-class pairs with an empty prediction, an empty ground truth, or exactly
one empty mask is reported with the results.

HD95 is computed between surface voxels and reported in mm, using the voxel
spacing (D,H,W order) from --spacing_json or --spacing. The TransUNet Synapse
volumes keep the original resolution but carry no spacing; prepare_synapse_spacing.py
reads it from the original Synapse images.

--stag_alpha sets the STAG gate strength at inference with the trained weights
unchanged (gate-strength sweep); results then go to eval_3d_alpha<value>.csv.

Usage:
    python eval_3d.py --exp_dir outputs_3d/synapse_ukanpp3d_seed2981 --spacing_json /data/synapse/spacing.json
    python eval_3d.py --exp_dir outputs_3d/brats_ukanpp3d_seed* --data_dir /data/brats2021
    python eval_3d.py --exp_dir outputs_3d/brats_ukanpp3d_seed2981 --data_dir /data/brats2021 --stag_alpha 0
"""
import argparse
import csv
import json
import os

import numpy as np
import torch
import yaml
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure

from archs_3d import STAGGate3D, UKANPP3D
from dataset_3d import get_dataset
from sliding_window import sliding_window_inference
from train_3d import DATASET_CONFIGS

CLASS_NAMES = {
    'synapse': ['Aorta', 'Gallbladder', 'Kidney_L', 'Kidney_R', 'Liver', 'Pancreas', 'Spleen', 'Stomach'],
    'acdc': ['RV', 'Myo', 'LV'],
    'brats2021': ['ET', 'TC', 'WT'],
}
DEFAULT_SPLIT = {'synapse': 'test', 'acdc': 'test', 'brats2021': 'val'}


def assert_independent_evaluation(config, dataset, split, data):
    """Reject a report split that overlaps the inner validation cases used for checkpointing."""
    inner_val = config.get('inner_val_cases')
    if inner_val is None:
        raise SystemExit('config.yml has no inner_val_cases: checkpoint selection provenance is unknown')
    if dataset == 'synapse' and split != 'test':
        raise SystemExit('Synapse checkpoints are trained on train cases only: report on the test split')
    overlap = sorted(set(data.sample_list) & set(inner_val))
    if overlap:
        raise SystemExit(f'{dataset} {split} overlaps inner validation cases: {overlap}')


def surface(mask):
    return mask ^ binary_erosion(mask, structure=generate_binary_structure(mask.ndim, 1))


def hd95(pred, gt, spacing=None):
    """95th percentile symmetric surface distance (same definition as medpy.metric.binary.hd95)."""
    box = tuple(slice(i.min(), i.max() + 1) for i in np.nonzero(pred | gt))
    pred, gt = pred[box], gt[box]
    sp, sg = surface(pred), surface(gt)
    d_pg = distance_transform_edt(~sg, sampling=spacing)[sp]
    d_gp = distance_transform_edt(~sp, sampling=spacing)[sg]
    return float(np.percentile(np.hstack([d_pg, d_gp]), 95))


def transunet_metrics(pred, gt, spacing, compute_hd):
    pred_empty = int(pred.sum()) == 0
    gt_empty = int(gt.sum()) == 0
    if not pred_empty and not gt_empty:
        dice = 2.0 * (pred & gt).sum() / (pred.sum() + gt.sum())
        return dice, hd95(pred, gt, spacing) if compute_hd else float('nan')
    if pred_empty and gt_empty:
        return 1.0, 0.0
    return 0.0, float('nan')


def column_mean(rows, key):
    vals = np.asarray([r[key] for r in rows], dtype=float)
    if key.endswith('_hd95'):
        vals = vals[np.isfinite(vals)]
    return float(np.mean(vals)) if len(vals) else float('nan')


def smoothed_dice(pred, gt, smooth=1e-5):
    return (2.0 * (pred & gt).sum() + smooth) / (pred.sum() + gt.sum() + smooth)


def class_masks(dataset, label):
    if dataset == 'brats2021':
        return [label == 3, (label == 1) | (label == 3), label >= 1]
    return [label == c for c in range(1, len(CLASS_NAMES[dataset]) + 1)]


def build_model(config, ds_cfg):
    return UKANPP3D(
        num_classes=ds_cfg['num_classes'], input_channels=ds_cfg['input_channels'],
        embed_dims=[int(x) for x in config['embed_dims'].split(',')],
        grid_sizes=[int(x) for x in config['grid_sizes'].split(',')],
        fusion_type=config.get('fusion_type', 'softmax'), no_kan=config.get('no_kan', False),
        use_stag=config.get('use_stag', False), stag_stages=config.get('stag_stages', 'dec'),
        stag_alpha=config.get('stag_alpha', 0.5), stag_norm=config.get('stag_norm', 'minmax'))


def evaluate(exp_dir, args):
    with open(os.path.join(exp_dir, 'config.yml')) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    dataset = config['dataset']
    ds_cfg = DATASET_CONFIGS[dataset]
    window = tuple(int(x) for x in config['crop_size'].split(',')) if config.get('crop_size') \
        else ds_cfg['crop_size']
    names = CLASS_NAMES[dataset]
    compute_hd = dataset == 'synapse' and not args.no_hd95 or args.hd95_all
    spacings = {}
    if args.spacing_json:
        with open(args.spacing_json) as f:
            spacings = json.load(f)
    default_spacing = [float(x) for x in args.spacing.split(',')] if args.spacing else None
    if compute_hd and not (default_spacing or spacings):
        raise SystemExit('HD95 is reported in mm: pass --spacing_json (Synapse: see '
                         'prepare_synapse_spacing.py) or --spacing, or use --no_hd95')

    model = build_model(config, ds_cfg)
    model.load_state_dict(torch.load(os.path.join(exp_dir, args.checkpoint), map_location='cpu'))
    model = model.to(args.device).eval()

    if args.stag_alpha is not None:
        gates = [m for m in model.modules() if isinstance(m, STAGGate3D)]
        if not gates:
            raise ValueError('--stag_alpha was given but the model has no STAG gates')
        for gate in gates:
            gate.alpha = args.stag_alpha
        print('STAG alpha set to %g on %d gate(s)' % (args.stag_alpha, len(gates)))

    data = get_dataset(dataset, args.data_dir or config['data_dir'], split=args.split or DEFAULT_SPLIT[dataset],
                       crop_size=window, augment=False, full_volume=True)
    assert_independent_evaluation(config, dataset, args.split or DEFAULT_SPLIT[dataset], data)
    loader = torch.utils.data.DataLoader(data, batch_size=1, shuffle=False, num_workers=args.num_workers)

    rows = []
    edge = {'empty_pred': 0, 'empty_gt': 0, 'one_sided': 0}
    for image, label, case in loader:
        spacing = spacings.get(case[0], default_spacing)
        if compute_hd and spacing is None:
            raise SystemExit(f'no voxel spacing for {case[0]}')
        logits = sliding_window_inference(image.to(args.device), model, window, args.overlap,
                                          args.sw_batch_size)
        pred = logits.argmax(1)[0].cpu().numpy()
        gt = label[0].numpy()
        row = {'case': case[0]}
        for name, p, g in zip(names, class_masks(dataset, pred), class_masks(dataset, gt)):
            pred_empty, gt_empty = not p.any(), not g.any()
            edge['empty_pred'] += int(pred_empty)
            edge['empty_gt'] += int(gt_empty)
            edge['one_sided'] += int(pred_empty != gt_empty)
            if dataset == 'brats2021':
                row[f'{name}_dice'] = smoothed_dice(p, g)
                if compute_hd:
                    row[f'{name}_hd95'] = transunet_metrics(p, g, spacing, True)[1]
            else:
                row[f'{name}_dice'], hd = transunet_metrics(p, g, spacing, compute_hd)
                if compute_hd:
                    row[f'{name}_hd95'] = hd
        rows.append(row)
        print(f"  {case[0]}: mean Dice {np.mean([row[f'{n}_dice'] for n in names]) * 100:.2f}")

    summary = {k: column_mean(rows, k) for k in rows[0] if k != 'case'}
    summary['Avg_dice'] = float(np.mean([summary[f'{n}_dice'] for n in names]))
    if compute_hd:
        hd_organs = [summary[f'{n}_hd95'] for n in names if np.isfinite(summary[f'{n}_hd95'])]
        summary['Avg_hd95'] = float(np.mean(hd_organs)) if hd_organs else float('nan')
    summary['n_empty_pred'] = edge['empty_pred']
    summary['n_empty_gt'] = edge['empty_gt']
    summary['n_one_sided'] = edge['one_sided']

    suffix = '' if args.stag_alpha is None else f'_alpha{args.stag_alpha:g}'
    with open(os.path.join(exp_dir, f'eval_3d_cases{suffix}.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(exp_dir, f'eval_3d{suffix}.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)

    print(f"{os.path.basename(exp_dir.rstrip('/'))} ({dataset}, {len(rows)} cases): "
          f"Avg Dice {summary['Avg_dice'] * 100:.2f}"
          + (f", Avg HD95 {summary['Avg_hd95']:.2f} mm" if compute_hd else ''))
    print('  ' + ', '.join(f"{n} {summary[f'{n}_dice'] * 100:.2f}" for n in names))
    print(f"  case-class pairs with empty prediction: {edge['empty_pred']}, "
          f"with empty ground truth: {edge['empty_gt']}, "
          f"with exactly one empty mask: {edge['one_sided']} "
          f"(of {len(rows) * len(names)})")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--exp_dir', nargs='+', required=True)
    parser.add_argument('--data_dir', default=None, help='defaults to data_dir in config.yml')
    parser.add_argument('--split', default=None, help='default: test (Synapse, ACDC), val (BraTS)')
    parser.add_argument('--checkpoint', default='model.pth')
    parser.add_argument('--overlap', default=0.5, type=float)
    parser.add_argument('--sw_batch_size', default=2, type=int)
    parser.add_argument('--stag_alpha', default=None, type=float,
                        help='override the STAG gate strength at inference (weights unchanged)')
    parser.add_argument('--spacing', default=None, help='voxel spacing in mm for all cases, "D,H,W"')
    parser.add_argument('--spacing_json', default=None,
                        help='JSON {case: [D, H, W]} spacing in mm (prepare_synapse_spacing.py)')
    parser.add_argument('--no_hd95', action='store_true', help='skip HD95 for Synapse')
    parser.add_argument('--hd95_all', action='store_true', help='also compute HD95 for ACDC and BraTS')
    parser.add_argument('--num_workers', default=2, type=int)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    for exp_dir in args.exp_dir:
        evaluate(exp_dir, args)


if __name__ == '__main__':
    main()
