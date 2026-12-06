"""Shared helpers: T2 intensity normalisation and NIfTI loading."""
import nibabel as nib
import numpy as np


def normalize_intensity(volume, vmax_percent=99.7):
    """Per axial slice: clip at the 99.7th percentile of the non-zero voxels and divide by it, giving [0, 1].
    volume: array (x, y, z). Slices with no non-zero voxels are left unchanged."""
    out = volume.astype(np.float32).copy()
    for i in range(out.shape[2]):
        img = out[:, :, i]
        nonzero = img > 0
        if not nonzero.any():
            continue
        vmax = np.percentile(img[nonzero], vmax_percent)
        img[img > vmax] = vmax
        out[:, :, i] = img / (vmax + 1e-6)
    return out


def load_volume(path):
    """Loads a NIfTI image as float32. A 4D image keeps its first volume."""
    im = nib.load(path)
    x = np.asarray(im.dataobj).astype(np.float32)
    if x.ndim == 4:
        x = x[..., 0]
        im = nib.Nifti1Image(x, im.affine, im.header)
        im.header.set_data_shape(x.shape)
    return x, im


def load_label(path):
    """Loads a label map; any label other than 1 (CSF) or 2 (brain) becomes 0 (background)."""
    y, im = load_volume(path)
    y = np.round(y)
    y[(y != 1) & (y != 2)] = 0
    return y.astype(np.uint8), im


def save_like(array, ref_img, path, dtype=np.float32):
    out = nib.Nifti1Image(array.astype(dtype), ref_img.affine, ref_img.header)
    out.set_data_dtype(dtype)
    out.header.set_slope_inter(1, 0)
    nib.save(out, path)
