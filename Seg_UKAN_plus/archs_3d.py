"""3D U-KAN++ architecture for volumetric medical image segmentation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from timm.models.layers import DropPath, trunc_normal_
from kan import KANLinear


class DWConv3D(nn.Module):
    """3D Depthwise Convolution with BN + ReLU."""
    def __init__(self, dim=768):
        super().__init__()
        self.dwconv = nn.Conv3d(dim, dim, 3, 1, 1, bias=True, groups=dim)
        self.bn = nn.BatchNorm3d(dim)
        self.relu = nn.ReLU()

    def forward(self, x, D, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, D, H, W)
        x = self.dwconv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class PatchEmbed3D(nn.Module):
    """3D Patch Embedding: P x P x P patches (P = 4) projected to tokens by a 3D conv."""
    def __init__(self, vol_size=96, patch_size=4, stride=2, in_chans=64, embed_dim=128):
        super().__init__()
        self.stride = stride
        # Output size is size / stride when the size is a multiple of the stride
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=(patch_size - stride) // 2)
        self.norm = nn.LayerNorm(embed_dim)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv3d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        # Zero-pad the end of each dimension to a multiple of the stride, e.g. the
        # depth of 1 left from a 16-slice ACDC patch, so the output is ceil(size / stride)
        pad = [(-s) % self.stride for s in x.shape[:1:-1]]
        x = F.pad(x, [p for q in pad for p in (0, q)])
        x = self.proj(x)
        _, _, D, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, D, H, W


class ConvLayer3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class D_ConvLayer3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, in_ch, 3, padding=1),
            nn.BatchNorm3d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class MSKANLayer3D(nn.Module):
    """Multi-scale KAN Layer (3D) with parallel branches at different grid resolutions."""
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 grid_sizes=[3, 5, 10], spline_order=3, fusion_type='softmax',
                 drop=0., no_kan=False):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.dim = in_features
        self.num_branches = len(grid_sizes)
        self.fusion_type = fusion_type

        kan_kwargs = dict(
            spline_order=spline_order, scale_noise=0.1, scale_base=1.0,
            scale_spline=1.0, base_activation=torch.nn.SiLU,
            grid_eps=0.02, grid_range=[-1, 1],
        )

        self.branches = nn.ModuleList()
        for g in grid_sizes:
            if not no_kan:
                branch = nn.ModuleDict({
                    'fc1': KANLinear(in_features, hidden_features, grid_size=g, **kan_kwargs),
                    'fc2': KANLinear(hidden_features, out_features, grid_size=g, **kan_kwargs),
                    'fc3': KANLinear(hidden_features, out_features, grid_size=g, **kan_kwargs),
                })
            else:
                branch = nn.ModuleDict({
                    'fc1': nn.Linear(in_features, hidden_features),
                    'fc2': nn.Linear(hidden_features, out_features),
                    'fc3': nn.Linear(hidden_features, out_features),
                })
            branch['dw1'] = DWConv3D(hidden_features)
            branch['dw2'] = DWConv3D(hidden_features)
            branch['dw3'] = DWConv3D(hidden_features)
            self.branches.append(branch)

        if self.num_branches > 1:
            if fusion_type == 'softmax':
                self.fusion_proj = nn.Linear(out_features * self.num_branches, self.num_branches)
            elif fusion_type == 'concat':
                self.fusion_conv = nn.Linear(out_features * self.num_branches, out_features)

        self.drop = nn.Dropout(drop)
        self.last_stag_token_map = None

    def _forward_branch(self, branch, x, D, H, W):
        B, N, C = x.shape
        out = branch['fc1'](x.reshape(B * N, C)).reshape(B, N, -1).contiguous()
        out = branch['dw1'](out, D, H, W)
        out = branch['fc2'](out.reshape(B * N, -1)).reshape(B, N, -1).contiguous()
        out = branch['dw2'](out, D, H, W)
        out = branch['fc3'](out.reshape(B * N, -1)).reshape(B, N, -1).contiguous()
        out = branch['dw3'](out, D, H, W)
        return out

    def forward(self, x, D, H, W):
        if self.num_branches == 1:
            self.last_stag_token_map = None
            return self._forward_branch(self.branches[0], x, D, H, W)

        branch_outputs = [self._forward_branch(b, x, D, H, W) for b in self.branches]

        # STAG token map: branch disagreement with the fused output, as in the 2D MSKANLayer
        if self.fusion_type == 'softmax':
            concat = torch.cat(branch_outputs, dim=-1)
            alpha = F.softmax(self.fusion_proj(concat), dim=-1)
            fused = sum(alpha[..., i:i+1] * branch_outputs[i] for i in range(self.num_branches))
            token_map = sum(
                alpha[..., i:i+1] * (branch_outputs[i] - fused).abs().mean(dim=-1, keepdim=True)
                for i in range(self.num_branches))
        elif self.fusion_type == 'concat':
            fused = self.fusion_conv(torch.cat(branch_outputs, dim=-1))
            token_map = sum(
                (branch_outputs[i] - fused).abs().mean(dim=-1, keepdim=True)
                for i in range(self.num_branches)) / self.num_branches
        elif self.fusion_type == 'sum':
            fused = sum(branch_outputs) / self.num_branches
            token_map = sum(
                (branch_outputs[i] - fused).abs().mean(dim=-1, keepdim=True)
                for i in range(self.num_branches)) / self.num_branches
        else:
            raise ValueError(f"Unknown fusion_type: {self.fusion_type}")
        self.last_stag_token_map = token_map
        return fused


class MSKANBlock3D(nn.Module):
    def __init__(self, dim, grid_sizes=[3, 5, 10], spline_order=3,
                 fusion_type='softmax', drop=0., drop_path=0.,
                 norm_layer=nn.LayerNorm, no_kan=False):
        super().__init__()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm = norm_layer(dim)
        self.last_stag_token_map = None
        self.layer = MSKANLayer3D(
            in_features=dim, hidden_features=dim,
            grid_sizes=grid_sizes, spline_order=spline_order,
            fusion_type=fusion_type, drop=drop, no_kan=no_kan,
        )

    def forward(self, x, D, H, W):
        x = x + self.drop_path(self.layer(self.norm(x), D, H, W))
        self.last_stag_token_map = self.layer.last_stag_token_map
        return x


class STAGGate3D(nn.Module):
    """Spline Transformation Attention Gate (3D): the 1x1 gate conv becomes 1x1x1."""
    def __init__(self, alpha=0.5, norm='minmax', eps=1e-6):
        super().__init__()
        self.alpha = alpha
        self.norm = norm
        self.eps = eps
        self.proj = nn.Conv3d(1, 1, kernel_size=1, bias=True)
        # Start close to identity to avoid destabilizing early training.
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, -4.0)

    def _normalize(self, x):
        if self.norm == 'none':
            return x
        if self.norm == 'sigmoid':
            return torch.sigmoid(x)
        if self.norm == 'minmax':
            x_min = x.amin(dim=(2, 3, 4), keepdim=True)
            x_max = x.amax(dim=(2, 3, 4), keepdim=True)
            return (x - x_min) / (x_max - x_min + self.eps)
        raise ValueError(f"Unknown STAG norm: {self.norm}")

    def forward(self, feat, token_map, D, H, W, detach=False):
        """
        Args:
            feat: (B, C, D, H, W)
            token_map: (B, N, 1)
        """
        if token_map is None:
            return feat, None

        gate = token_map.transpose(1, 2).reshape(feat.size(0), 1, D, H, W)
        if detach:
            gate = gate.detach()
        gate = self._normalize(gate)
        gate = torch.sigmoid(self.proj(gate))
        feat = feat * (1.0 + self.alpha * gate)
        return feat, gate


def _up(feat, size):
    return F.relu(F.interpolate(feat, size=size, mode='trilinear', align_corners=False))


class UKANPP3D(nn.Module):
    """3D U-KAN++ with Multi-scale KAN Blocks for volumetric segmentation."""
    def __init__(self, num_classes, input_channels=1, embed_dims=[64, 128, 256],
                 grid_sizes=[3, 5, 10], fusion_type='softmax', no_kan=False,
                 drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm,
                 depths=[1, 1, 1], use_stag=False, stag_stages='dec', stag_alpha=0.5,
                 stag_detach=False, stag_norm='minmax', **kwargs):
        super().__init__()

        kan_input_dim = embed_dims[0]

        # Encoder conv stages
        self.encoder1 = ConvLayer3D(input_channels, kan_input_dim // 4)
        self.encoder2 = ConvLayer3D(kan_input_dim // 4, kan_input_dim // 2)
        self.encoder3 = ConvLayer3D(kan_input_dim // 2, kan_input_dim)

        self.norm3 = norm_layer(embed_dims[1])
        self.norm4 = norm_layer(embed_dims[2])
        self.dnorm3 = norm_layer(embed_dims[1])
        self.dnorm4 = norm_layer(embed_dims[0])

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        ms_kwargs = dict(grid_sizes=grid_sizes, fusion_type=fusion_type, no_kan=no_kan)

        # Encoder KAN stages
        self.patch_embed3 = PatchEmbed3D(patch_size=4, stride=2,
                                         in_chans=embed_dims[0], embed_dim=embed_dims[1])
        self.patch_embed4 = PatchEmbed3D(patch_size=4, stride=2,
                                         in_chans=embed_dims[1], embed_dim=embed_dims[2])

        self.block1 = nn.ModuleList([MSKANBlock3D(
            dim=embed_dims[1], drop=drop_rate, drop_path=dpr[0],
            norm_layer=norm_layer, **ms_kwargs)])
        self.block2 = nn.ModuleList([MSKANBlock3D(
            dim=embed_dims[2], drop=drop_rate, drop_path=dpr[1],
            norm_layer=norm_layer, **ms_kwargs)])

        # Decoder KAN stages
        self.dblock1 = nn.ModuleList([MSKANBlock3D(
            dim=embed_dims[1], drop=drop_rate, drop_path=dpr[0],
            norm_layer=norm_layer, **ms_kwargs)])
        self.dblock2 = nn.ModuleList([MSKANBlock3D(
            dim=embed_dims[0], drop=drop_rate, drop_path=dpr[1],
            norm_layer=norm_layer, **ms_kwargs)])

        # Decoder conv stages
        self.decoder1 = D_ConvLayer3D(embed_dims[2], embed_dims[1])
        self.decoder2 = D_ConvLayer3D(embed_dims[1], embed_dims[0])
        self.decoder3 = D_ConvLayer3D(embed_dims[0], embed_dims[0] // 2)
        self.decoder4 = D_ConvLayer3D(embed_dims[0] // 2, embed_dims[0] // 4)
        self.decoder5 = D_ConvLayer3D(embed_dims[0] // 4, embed_dims[0] // 4)

        self.final = nn.Conv3d(embed_dims[0] // 4, num_classes, kernel_size=1)

        self.use_stag = use_stag
        self.stag_detach = stag_detach
        self.last_stag_maps = {}
        self.stag_dec1 = None
        self.stag_dec2 = None
        if use_stag:
            if stag_stages in ('all', 'dec', 'dec1', 'dec12'):
                self.stag_dec1 = STAGGate3D(alpha=stag_alpha, norm=stag_norm)
            if stag_stages in ('all', 'dec', 'dec2', 'dec12'):
                self.stag_dec2 = STAGGate3D(alpha=stag_alpha, norm=stag_norm)

    @staticmethod
    def _collect_stag_map(blocks):
        maps = [blk.last_stag_token_map for blk in blocks
                if getattr(blk, 'last_stag_token_map', None) is not None]
        if not maps:
            return None
        return torch.stack(maps, dim=0).mean(dim=0)

    def forward(self, x):
        return self.decode(*self.encode(x), x.shape[2:])

    def encode(self, x):
        """Shared encoder: bottleneck features and skip connections (t1, t2, t3, t4)."""
        B = x.shape[0]

        # Encoder conv stages
        out = F.relu(F.max_pool3d(self.encoder1(x), 2, 2))
        t1 = out
        out = F.relu(F.max_pool3d(self.encoder2(out), 2, 2))
        t2 = out
        out = F.relu(F.max_pool3d(self.encoder3(out), 2, 2))
        t3 = out

        # Tokenized MS-KAN stage 1
        out, D, H, W = self.patch_embed3(out)
        for blk in self.block1:
            out = blk(out, D, H, W)
        out = self.norm3(out)
        out = out.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()
        t4 = out

        # Bottleneck
        out, D, H, W = self.patch_embed4(out)
        for blk in self.block2:
            out = blk(out, D, H, W)
        out = self.norm4(out)
        out = out.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()
        return out, (t1, t2, t3, t4)

    def decode(self, bottleneck, skips, size):
        """Segmentation decoder; logits at the spatial size of the input."""
        t1, t2, t3, t4 = skips
        B = bottleneck.shape[0]
        self.last_stag_maps = {}

        # Each stage is upsampled to the size of its skip connection, which is twice
        # the input size unless a dimension was odd in the encoder
        out = _up(self.decoder1(bottleneck), t4.shape[2:])
        out = torch.add(out, t4)
        _, _, D, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)
        for blk in self.dblock1:
            out = blk(out, D, H, W)

        out = self.dnorm3(out)
        out = out.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()
        if self.stag_dec1 is not None:
            out, gate = self.stag_dec1(out, self._collect_stag_map(self.dblock1), D, H, W,
                                       detach=self.stag_detach)
            self.last_stag_maps['dec1'] = gate
        out = _up(self.decoder2(out), t3.shape[2:])
        out = torch.add(out, t3)
        _, _, D, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)
        for blk in self.dblock2:
            out = blk(out, D, H, W)

        out = self.dnorm4(out)
        out = out.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()
        if self.stag_dec2 is not None:
            out, gate = self.stag_dec2(out, self._collect_stag_map(self.dblock2), D, H, W,
                                       detach=self.stag_detach)
            self.last_stag_maps['dec2'] = gate

        out = _up(self.decoder3(out), t2.shape[2:])
        out = torch.add(out, t2)
        out = _up(self.decoder4(out), t1.shape[2:])
        out = torch.add(out, t1)
        out = _up(self.decoder5(out), size)

        return self.final(out)


class GenDecoder3D(nn.Module):
    """DDPM noise predictor on the shared 3D encoder features (USG generation branch).

    3D counterpart of usg_train.GenDecoder: FR-KAN blocks at the two token stages,
    convolutional upsampling with the encoder skip connections, and a timestep
    embedding added at the bottleneck and at every decoder stage. The noisy input
    is concatenated at full resolution.
    """
    def __init__(self, in_channels=1, embed_dims=[64, 128, 256], grid_sizes=[3, 5, 10],
                 fusion_type='softmax', no_kan=False, T=1000):
        super().__init__()
        e0, e1, e2 = embed_dims
        tdim = e2

        self.register_buffer('time_freqs', self._sinusoidal_embedding(T, tdim))
        self.time_embed = nn.Sequential(
            nn.Linear(tdim, tdim * 4),
            nn.SiLU(),
            nn.Linear(tdim * 4, tdim),
        )
        # bottleneck, dec1, dec2, dec3, dec4, full resolution
        self.time_proj = nn.ModuleList(
            [nn.Linear(tdim, w) for w in (e2, e1, e0, e0 // 2, e0 // 4, e0 // 4)])

        ms_kwargs = dict(grid_sizes=grid_sizes, fusion_type=fusion_type, no_kan=no_kan)
        self.decoder1 = D_ConvLayer3D(e2, e1)
        self.dblock1 = nn.ModuleList([MSKANBlock3D(dim=e1, **ms_kwargs)])
        self.dnorm3 = nn.LayerNorm(e1)
        self.decoder2 = D_ConvLayer3D(e1, e0)
        self.dblock2 = nn.ModuleList([MSKANBlock3D(dim=e0, **ms_kwargs)])
        self.dnorm4 = nn.LayerNorm(e0)
        self.decoder3 = D_ConvLayer3D(e0, e0 // 2)
        self.decoder4 = D_ConvLayer3D(e0 // 2, e0 // 4)
        self.decoder5 = D_ConvLayer3D(e0 // 4, e0 // 4)
        self.head = D_ConvLayer3D(e0 // 4 + in_channels, e0 // 4)
        self.final = nn.Conv3d(e0 // 4, in_channels, kernel_size=1)

    @staticmethod
    def _sinusoidal_embedding(T, dim):
        pos = torch.arange(T).float()
        half_dim = dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim).float() * -emb)
        emb = pos[:, None] * emb[None, :]
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)  # (T, dim)

    @staticmethod
    def _kan_stage(out, blocks, norm):
        B, _, D, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)
        for blk in blocks:
            out = blk(out, D, H, W)
        out = norm(out)
        return out.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()

    def forward(self, bottleneck, skips, t, x_t):
        """
        Args:
            bottleneck: (B, C, d, h, w) bottleneck features of the noisy input
            skips: encoder skip connections (t1, t2, t3, t4)
            t: (B,) integer timesteps
            x_t: (B, in_channels, D, H, W) noisy input in [-1, 1] space

        Returns:
            noise_pred: (B, in_channels, D, H, W) predicted noise
        """
        t1, t2, t3, t4 = skips
        emb = self.time_embed(self.time_freqs[t])
        tb, td1, td2, td3, td4, td5 = [p(emb)[:, :, None, None, None] for p in self.time_proj]

        out = _up(self.decoder1(bottleneck + tb), t4.shape[2:])
        out = self._kan_stage(out + t4 + td1, self.dblock1, self.dnorm3)
        out = _up(self.decoder2(out), t3.shape[2:])
        out = self._kan_stage(out + t3 + td2, self.dblock2, self.dnorm4)
        out = _up(self.decoder3(out), t2.shape[2:]) + t2 + td3
        out = _up(self.decoder4(out), t1.shape[2:]) + t1 + td4
        out = _up(self.decoder5(out), x_t.shape[2:])
        out = self.head(torch.cat([out + td5, x_t], dim=1))
        return self.final(out)


class USGModel3D(nn.Module):
    """3D USG model: UKANPP3D segmentation network and GenDecoder3D on its shared encoder."""
    def __init__(self, seg_model, gen_decoder):
        super().__init__()
        self.seg_model = seg_model
        self.gen_decoder = gen_decoder

    def forward(self, x, mode='seg', t=None, x_t=None):
        """mode='seg': x is a normalized patch. mode='gen': x_t is the noisy patch in
        [-1, 1] and x is x_t mapped back to the normalized intensity range."""
        if mode == 'seg':
            return self.seg_model(x)
        if mode == 'gen':
            bottleneck, skips = self.seg_model.encode(x)
            return self.gen_decoder(bottleneck, skips, t, x_t)
        raise ValueError(f'Unknown mode: {mode}')
