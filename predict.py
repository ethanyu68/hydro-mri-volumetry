"""Segments new T2 scans with a trained model and reports CSF and brain volumes.

  python predict.py -i scans/ -o out/ \
      -m $nnUNet_results/Dataset504_HydroT2/nnUNetTrainerDenseNet__nnUNetPlans__2d

Input: a folder of T2 NIfTI files (*.nii.gz), as acquired; they are intensity-normalised here, exactly as for training.
Output: one label map per scan (<case>.nii.gz; 0 background, 1 CSF, 2 brain) on the scan's own voxel grid, and
volumes.csv with CSF and brain volumes in mL (voxel count x voxel volume of the original scan).
Inference uses nnU-Net's sliding window (tile step 0.5, Gaussian weighting) with mirroring; --no_mirror turns
mirroring off (faster).
"""
import argparse
import glob
import os
import tempfile

import nibabel as nib
import numpy as np
import pandas as pd
import torch

from hydroseg_preprocess import load_volume, normalize_intensity, save_like


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-i', required=True, help='folder of T2 scans (*.nii.gz)')
    ap.add_argument('-o', required=True, help='output folder')
    ap.add_argument('-m', required=True, help='trained model folder (contains fold_0/, plans.json, dataset.json)')
    ap.add_argument('-f', nargs='+', default=['0'], help='fold(s) to use (default 0)')
    ap.add_argument('--checkpoint', default='checkpoint_final.pth')
    ap.add_argument('--no_mirror', action='store_true', help='disable test-time mirroring')
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    a = ap.parse_args()

    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    scans = sorted(glob.glob(os.path.join(a.i, '*.nii.gz')))
    if not scans:
        raise SystemExit(f'no *.nii.gz files in {a.i}')
    os.makedirs(a.o, exist_ok=True)
    cases = [os.path.basename(p)[:-len('.nii.gz')] for p in scans]

    with tempfile.TemporaryDirectory() as tmp:
        for p, c in zip(scans, cases):
            x, im = load_volume(p)
            save_like(normalize_intensity(x), im, os.path.join(tmp, f'{c}_0000.nii.gz'))
        dev = torch.device(a.device)
        pred = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=not a.no_mirror,
                               perform_everything_on_device=dev.type == 'cuda', device=dev, verbose=False,
                               allow_tqdm=True)
        folds = tuple(int(f) if f != 'all' else f for f in a.f)
        pred.initialize_from_trained_model_folder(a.m, use_folds=folds, checkpoint_name=a.checkpoint)
        pred.predict_from_files(tmp, a.o, save_probabilities=False, overwrite=True,
                                num_processes_preprocessing=2, num_processes_segmentation_export=2)

    rows = []
    for c in cases:
        im = nib.load(os.path.join(a.o, f'{c}.nii.gz'))
        seg = np.asarray(im.dataobj)
        vox_ml = float(np.prod(im.header.get_zooms()[:3])) / 1000
        rows.append({'case': c, 'csf_ml': (seg == 1).sum() * vox_ml, 'brain_ml': (seg == 2).sum() * vox_ml})
    pd.DataFrame(rows).round(2).to_csv(os.path.join(a.o, 'volumes.csv'), index=False)
    print(pd.DataFrame(rows).round(1).to_string(index=False))


if __name__ == '__main__':
    main()
