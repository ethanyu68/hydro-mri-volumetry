# CSF and brain volumetry from infant T2-weighted MRI

Code for a compact DenseNet encoder–decoder that segments **cerebrospinal fluid (CSF)** and **brain parenchyma** on
T2-weighted MRI of infants with hydrocephalus, and reports their volumes in mL. The model has 3.75M parameters. It is
trained and run inside the [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) framework, which handles data loading,
resampling, augmentation, sliding-window inference and export.

> No patient data and no trained weights are included in this repository.

## What is in this repository

| File | Purpose |
|---|---|
| `nnunet_trainer/nnUNetTrainerDenseNet.py` | The network and the nnU-Net trainer (`nnUNetTrainerDenseNet`), in one file. |
| `hydroseg_preprocess.py` | T2 intensity normalisation and NIfTI helpers, shared by all scripts. |
| `prepare_dataset.py` | Converts your scans and label maps into an nnU-Net dataset, with the model's normalisation. |
| `predict.py` | Segments new scans and writes CSF and brain volumes to `volumes.csv`. |
| `evaluate.py` | Dice, relative volume error (RVE) and absolute RVE (ARVE) against reference label maps. |
| `scripts/install_trainer.sh` | Makes the trainer visible to nnU-Net. |

## Method in brief

**Labels:** 0 = background, 1 = CSF, 2 = brain parenchyma.

**Pre-processing:**
1. Each axial slice of the T2 scan is clipped at the 99.7th percentile of its non-zero voxels and scaled to [0, 1] (`prepare_dataset.py`, `predict.py`).
2. nnU-Net then resamples the slices in-plane to the dataset's median spacing. For our data this was 0.39 mm.

**Network:** a 2D DenseNet encoder (three dense blocks) and a DenseNet decoder (three dense blocks) with skip connections.
- The single T2 channel is fed as three channels, using ImageNet mean and SD.
- During training, extra 1×1 output heads at 1/2, 1/4 and 1/8 resolution provide deep supervision.

**Training:**
- **Loss:** Dice + cross-entropy, with deep supervision.
- **Optimiser:** SGD, Nesterov momentum 0.99, weight decay 3×10⁻⁵.
- **Learning rate:** 1×10⁻² peak. Linear warm-up over the first 50 epochs, then polynomial decay (exponent 0.9).
- **Length and batches:** 1000 epochs × 250 iterations; batch size 8; 512 × 448 patches.
- **Initialisation:** random (Kaiming); no pre-training.
- **Augmentation:** nnU-Net's default 2D augmentation.
- **Speed:** one epoch took about 50 s on an NVIDIA RTX 3090 (24 GB).

**Inference:**
- nnU-Net sliding window: tile step 0.5, Gaussian weighting, test-time mirroring.
- Label maps are resampled back to each scan's own voxel grid. Volumes therefore use the original voxel size.

## Installation

Tested with Python 3.10, PyTorch 2.6 (CUDA 12.4), nnU-Net 2.8.1 on Linux.

```bash
conda create -n hydroseg python=3.10 -y
conda activate hydroseg
pip install torch --index-url https://download.pytorch.org/whl/cu124   # choose the build for your CUDA version
pip install -r requirements.txt
bash scripts/install_trainer.sh
```

nnU-Net needs three folders, set as environment variables:

```bash
export nnUNet_raw=/path/to/nnUNet_raw
export nnUNet_preprocessed=/path/to/nnUNet_preprocessed
export nnUNet_results=/path/to/nnUNet_results
```

## 1. Prepare the data

Arrange your scans as below. File names are your own case IDs: **do not use patient names, record numbers or dates.**

```
my_data/
  imagesTr/case001.nii.gz   T2 scans for training and validation
  labelsTr/case001.nii.gz   matching label maps (0 / 1 / 2)
  imagesTs/case101.nii.gz   optional hold-out test scans
```

```bash
python prepare_dataset.py --src my_data --id 504 --name HydroT2
nnUNetv2_plan_and_preprocess -d 504 -c 2d --verify_dataset_integrity
```

**Train / validation split.** By default nnU-Net makes its own 5-fold split. To use a fixed split instead (as in the
paper), write a JSON file `{"train": ["case001", ...], "val": ["case050", ...]}` and run:

```bash
python prepare_dataset.py --id 504 --name HydroT2 --split split.json
```

This becomes fold 0.

## 2. Train

```bash
nnUNetv2_train 504 2d 0 -tr nnUNetTrainerDenseNet
```

- **Network:** `nnUNetPlans.json` still lists nnU-Net's own U-Net architecture. The trainer ignores it and builds the DenseNet. Patch size, spacing and augmentation still come from the plans.
- **Memory:** batch size 8 with 512 × 448 patches needs a GPU with about 24 GB. On a smaller GPU, lower `self.batch_size` in the trainer.
- **Installation check:** `nnUNetv2_train 504 2d 0 -tr nnUNetTrainerDenseNet_smoke` runs two very short epochs.
- **Non-finite loss:** if the training loss ever becomes non-finite (NaN or infinite), the run stops with an error rather than continuing.

## 3. Segment new scans and measure volumes

```bash
python predict.py -i new_scans/ -o predictions/ \
    -m $nnUNet_results/Dataset504_HydroT2/nnUNetTrainerDenseNet__nnUNetPlans__2d
```

- **Input:** `new_scans/` holds T2 scans as acquired (`*.nii.gz`). `predict.py` normalises them itself, so do not normalise them first.
- **Output:** one label map per scan, plus `predictions/volumes.csv` with CSF and brain volumes in mL.
- **Options:**
  - `--no_mirror` turns test-time mirroring off. It is about four times fewer network passes, with a small change in accuracy.
  - `--device cpu` runs on the CPU (slow).

## 4. Evaluate against reference labels

```bash
python evaluate.py --pred predictions/ --ref my_labelsTs/ --csv metrics.csv
```

It reports, per scan and as mean ± SD, separately for CSF and brain:
- Dice;
- RVE = (V_pred − V_ref) / V_ref;
- ARVE = |RVE|.

## Settings used in the paper

- **Data:** 167 T2-weighted scans.
  - 33 scans were held out for testing.
  - Of the remaining scans, 93 were used for training and 39 for validation, split by patient (fold 0, fixed split).
- **Model:** the final checkpoint (`checkpoint_final.pth`, epoch 1000) of fold 0. No ensembling.
- **Inference:** the default settings above, including mirroring.

The patient data cannot be shared.

## Citation

The manuscript is under review; the citation will be added here.

The framework should also be cited: Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. *nnU-Net: a self-configuring
method for deep learning-based biomedical image segmentation.* Nature Methods 18, 203–211 (2021).
