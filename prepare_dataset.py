"""Converts a folder of T2 scans and label maps into an nnU-Net v2 raw dataset, with the model's intensity normalisation.

Input layout (file names are your own case IDs; do not use patient names or record numbers):
  <src>/imagesTr/<case>.nii.gz   T2 scans used for training and validation
  <src>/labelsTr/<case>.nii.gz   label maps, 0 background, 1 CSF, 2 brain parenchyma
  <src>/imagesTs/<case>.nii.gz   (optional) hold-out test scans

Output: $nnUNet_raw/Dataset<ID>_<name>/ with imagesTr, labelsTr, imagesTs and dataset.json. The T2 channel is
normalised per slice to [0, 1] here, so it is declared 'noNorm' and nnU-Net does not normalise it again.

  python prepare_dataset.py --src /data/hydro --id 504 --name HydroT2
  nnUNetv2_plan_and_preprocess -d 504 -c 2d --verify_dataset_integrity
  python prepare_dataset.py --id 504 --name HydroT2 --split split.json     # optional: your own train / val split
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

from hydroseg_preprocess import load_label, load_volume, normalize_intensity, save_like


def case_id(path):
    return os.path.basename(path)[:-len('.nii.gz')]


def write_image(job):
    src, dst = job
    x, im = load_volume(src)
    save_like(normalize_intensity(x), im, dst)
    return dst


def write_label(job):
    src, dst = job
    y, im = load_label(src)
    save_like(y, im, dst, dtype='uint8')
    return dst


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', help='input folder with imagesTr/, labelsTr/ and optionally imagesTs/')
    ap.add_argument('--id', type=int, required=True, help='nnU-Net dataset ID, e.g. 504')
    ap.add_argument('--name', required=True, help='dataset name, e.g. HydroT2')
    ap.add_argument('--split', help='JSON {"train": [case, ...], "val": [case, ...]}; written as fold 0 of '
                                    'splits_final.json (run after nnUNetv2_plan_and_preprocess)')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    ds = f'Dataset{a.id:03d}_{a.name}'

    if a.split:
        s = json.load(open(a.split))
        dst = os.path.join(os.environ['nnUNet_preprocessed'], ds, 'splits_final.json')
        json.dump([{'train': s['train'], 'val': s['val']}], open(dst, 'w'), indent=1)
        print(f'wrote {dst}: {len(s["train"])} train, {len(s["val"])} val cases (fold 0)')
        raise SystemExit

    raw = os.path.join(os.environ['nnUNet_raw'], ds)
    for d in ('imagesTr', 'labelsTr', 'imagesTs'):
        os.makedirs(os.path.join(raw, d), exist_ok=True)
    tr = sorted(glob.glob(os.path.join(a.src, 'imagesTr', '*.nii.gz')))
    ts = sorted(glob.glob(os.path.join(a.src, 'imagesTs', '*.nii.gz')))
    missing = [case_id(p) for p in tr if not os.path.exists(os.path.join(a.src, 'labelsTr', os.path.basename(p)))]
    if missing:
        raise SystemExit(f'no label map for: {missing}')
    img_jobs = [(p, os.path.join(raw, 'imagesTr', case_id(p) + '_0000.nii.gz')) for p in tr] + \
               [(p, os.path.join(raw, 'imagesTs', case_id(p) + '_0000.nii.gz')) for p in ts]
    lab_jobs = [(os.path.join(a.src, 'labelsTr', os.path.basename(p)), os.path.join(raw, 'labelsTr', os.path.basename(p)))
                for p in tr]
    with Pool(a.workers) as pool:
        for n, _ in enumerate(pool.imap_unordered(write_image, img_jobs)):
            print(f'image {n + 1}/{len(img_jobs)}', flush=True)
        for n, _ in enumerate(pool.imap_unordered(write_label, lab_jobs)):
            print(f'label {n + 1}/{len(lab_jobs)}', flush=True)
    json.dump({'channel_names': {'0': 'noNorm'}, 'labels': {'background': 0, 'CSF': 1, 'brain': 2},
               'numTraining': len(tr), 'file_ending': '.nii.gz'}, open(os.path.join(raw, 'dataset.json'), 'w'), indent=1)
    print(f'{ds}: {len(tr)} training and {len(ts)} test scans written to {raw}')
