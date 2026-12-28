"""Preprocessing shared by dataset prep, training and inference.

Training and inference must normalise images identically, which is why this
lives in one place. Inputs are expected to be skull-stripped and co-registered
already, as MU-Glioma-Post and BraTS are (both are in SRI24 atlas space).

TODO: raw hospital DICOM import (registration + skull stripping) isn't handled.
"""

from __future__ import annotations

from dataclasses import dataclass

import nibabel as nib
import numpy as np
from scipy import ndimage

from .labels import SEQUENCES


@dataclass
class Volume4:
    data: np.ndarray  # float32, shape (4, X, Y, Z), channel order = SEQUENCES
    affine: np.ndarray  # 4x4 voxel-to-world matrix of the input grid
    spacing: tuple[float, float, float]  # voxel size in mm


class InputError(ValueError):
    """Bad uploads. The message is shown to the user, so it says what to fix."""


def load_sequences(paths: dict[str, str]) -> Volume4:
    # Everything is reoriented to RAS first so a scan saved in another orientation
    # doesn't get silently mis-registered against the others.
    missing = [s for s in SEQUENCES if s not in paths]
    if missing:
        raise InputError(f"Missing sequences: {', '.join(missing)}")
    imgs = {s: nib.as_closest_canonical(nib.load(paths[s])) for s in SEQUENCES}
    ref = imgs[SEQUENCES[0]]
    for s, im in imgs.items():
        if im.shape[:3] != ref.shape[:3]:
            raise InputError(
                f"{s} has shape {im.shape[:3]} but {SEQUENCES[0]} has {ref.shape[:3]}. "
                "All four sequences must be co-registered to the same grid."
            )
        if not np.allclose(im.affine, ref.affine, atol=1e-2):
            raise InputError(
                f"{s} is not aligned with {SEQUENCES[0]} (different affine). "
                "Co-register the sequences before uploading."
            )
    data = np.stack([np.asarray(imgs[s].dataobj, dtype=np.float32)[..., 0]
                     if imgs[s].ndim == 4 else np.asarray(imgs[s].dataobj, dtype=np.float32)
                     for s in SEQUENCES])
    spacing = tuple(float(z) for z in ref.header.get_zooms()[:3])
    return Volume4(data=data, affine=ref.affine.copy(), spacing=spacing)  # type: ignore[arg-type]


def zscore_nonzero(data: np.ndarray) -> np.ndarray:
    # Normalise over brain voxels only. Including the zero background would drag
    # the mean down and change with how much empty space is in the field of view.
    out = np.zeros_like(data, dtype=np.float32)
    for c in range(data.shape[0]):
        ch = data[c]
        brain = ch != 0
        if brain.sum() < 10:
            continue
        mu, sd = ch[brain].mean(), ch[brain].std()
        out[c][brain] = (ch[brain] - mu) / (sd + 1e-8)
    return out


def resample(data: np.ndarray, spacing, target_spacing, order: int) -> np.ndarray:
    factors = [s / t for s, t in zip(spacing, target_spacing)]
    if np.allclose(factors, 1.0):
        return data
    if data.ndim == 4:
        return np.stack([ndimage.zoom(c, factors, order=order) for c in data])
    return ndimage.zoom(data, factors, order=order)


def brain_bbox(data: np.ndarray, margin: int = 2) -> tuple[slice, slice, slice]:
    nz = np.any(data != 0, axis=0)
    if not nz.any():
        return tuple(slice(0, s) for s in nz.shape)  # type: ignore[return-value]
    idx = np.where(nz)
    return tuple(
        slice(max(int(i.min()) - margin, 0), min(int(i.max()) + margin + 1, n))
        for i, n in zip(idx, nz.shape)
    )  # type: ignore[return-value]


def prepare_for_model(vol: Volume4, target_spacing) -> tuple[np.ndarray, dict]:
    # The model works at 1.5 mm: 1 mm would be ~3.4x the memory for a small
    # accuracy gain, which free Colab couldn't afford.
    norm = zscore_nonzero(vol.data)
    res = resample(norm, vol.spacing, target_spacing, order=1)
    bbox = brain_bbox(res)
    cropped = res[(slice(None),) + bbox]
    info = {"resampled_shape": res.shape[1:], "bbox": bbox,
            "orig_shape": vol.data.shape[1:]}
    return cropped.astype(np.float32), info


def restore_to_input_grid(arr: np.ndarray, info: dict, order: int,
                          fill: float = 0.0) -> np.ndarray:
    multi = arr.ndim == 4
    shape = info["resampled_shape"]
    full = np.full(((arr.shape[0],) if multi else ()) + tuple(shape), fill, dtype=arr.dtype)
    if multi:
        full[(slice(None),) + info["bbox"]] = arr
    else:
        full[info["bbox"]] = arr
    target = info["orig_shape"]
    factors = [t / s for t, s in zip(target, shape)]
    if np.allclose(factors, 1.0):
        return full
    if multi:
        out = np.stack([ndimage.zoom(c, factors, order=order) for c in full])
    else:
        out = ndimage.zoom(full, factors, order=order)
    # ndimage.zoom rounds sizes, so the result can be one voxel off; force the exact shape
    sl = tuple(slice(0, t) for t in target)
    pad = [(0, max(t - o, 0)) for t, o in zip(target, out.shape[-3:])]
    if multi:
        out = np.pad(out, [(0, 0)] + pad)[(slice(None),) + sl]
    else:
        out = np.pad(out, pad)[sl]
    return out
