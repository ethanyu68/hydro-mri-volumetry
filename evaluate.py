"""Compares predicted label maps with reference label maps, scan by scan.

  python evaluate.py --pred out/ --ref labelsTs/ --csv metrics.csv

Both folders hold <case>.nii.gz label maps (0 background, 1 CSF, 2 brain) on the same voxel grid.
For CSF and brain separately, per scan:
  Dice  = 2|P n G| / (|P| + |G|)
  RVE   = (V_pred - V_ref) / V_ref        relative volume error (signed)
  ARVE  = |RVE|                           absolute relative volume error
  volumes in mL (voxel count x voxel volume of the reference scan)
Prints the mean and SD over scans.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from hydroseg_preprocess import load_volume


def metrics(pred, gt, vox_ml):
    row = {}
    for name, c in (('csf', 1), ('brain', 2)):
        p, g = pred == c, gt == c
        row[f'dice_{name}'] = 2 * np.logical_and(p, g).sum() / (p.sum() + g.sum())
        row[f'vol_ref_{name}_ml'] = g.sum() * vox_ml
        row[f'vol_pred_{name}_ml'] = p.sum() * vox_ml
        row[f'rve_{name}'] = (p.sum() - g.sum()) / g.sum()
        row[f'arve_{name}'] = abs(row[f'rve_{name}'])
    return row


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred', required=True)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--csv', default='metrics.csv')
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(a.ref, '*.nii.gz'))):
        c = os.path.basename(f)[:-len('.nii.gz')]
        gt, im = load_volume(f)
        pr, _ = load_volume(os.path.join(a.pred, c + '.nii.gz'))
        if pr.shape != gt.shape:
            raise SystemExit(f'{c}: prediction {pr.shape} and reference {gt.shape} differ in shape')
        vox_ml = float(np.prod(im.header.get_zooms()[:3])) / 1000
        rows.append({'case': c, **metrics(np.round(pr).astype(int), np.round(gt).astype(int), vox_ml)})
    d = pd.DataFrame(rows)
    d.to_csv(a.csv, index=False)
    cols = ['dice_csf', 'dice_brain', 'arve_csf', 'arve_brain', 'rve_csf', 'rve_brain']
    print(f'{len(d)} scans')
    print((d[cols].agg(['mean', 'std']) * 100).round(2).T.rename(columns={'mean': 'mean %', 'std': 'SD %'}).to_string())
