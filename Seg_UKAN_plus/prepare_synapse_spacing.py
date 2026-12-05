"""Voxel spacing of the Synapse cases for HD95 in mm (eval_3d.py --spacing_json).

The TransUNet Synapse volumes (caseXXXX) keep the resolution of the original
Synapse images (RawData/Training/img/imgXXXX.nii.gz) but carry no spacing.
This script reads pixdim from the original NIfTI headers and writes it in the
(D, H, W) order of the volumes: slice spacing, then the in-plane spacing.

Usage:
    python prepare_synapse_spacing.py --img_dir /path/to/RawData/Training/img \
        --out /path/to/synapse/spacing.json
"""
import argparse
import glob
import gzip
import json
import os
import re
import struct


def nifti_spacing(path):
    """(x, y, z) voxel spacing from a NIfTI-1 header."""
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rb') as f:
        header = f.read(348)
    endian = '<' if struct.unpack('<i', header[:4])[0] == 348 else '>'
    return struct.unpack(endian + '8f', header[76:108])[1:4]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--img_dir', required=True, help='directory with the original imgXXXX.nii.gz')
    parser.add_argument('--out', required=True, help='output JSON {caseXXXX: [D, H, W]}')
    args = parser.parse_args()

    spacing = {}
    for path in sorted(glob.glob(os.path.join(args.img_dir, 'img*.nii*'))):
        match = re.match(r'img(\d+)\.nii', os.path.basename(path))
        if match is None:
            continue
        sx, sy, sz = (float(f'{v:.7g}') for v in nifti_spacing(path))
        if sx != sy:
            print(f'warning: {os.path.basename(path)} has anisotropic in-plane spacing {sx} x {sy}')
        spacing[f'case{match.group(1)}'] = [sz, sy, sx]
    if not spacing:
        raise SystemExit(f'no imgXXXX.nii(.gz) files in {args.img_dir}')

    with open(args.out, 'w') as f:
        json.dump(spacing, f, indent=1)
    print(f'{len(spacing)} cases -> {args.out}')


if __name__ == '__main__':
    main()
