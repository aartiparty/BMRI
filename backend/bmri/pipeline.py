"""Segment one visit and save everything the app needs to display it."""

from __future__ import annotations

import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np

from .labels import SEQUENCES
from .measure import Atlas, compute_volumes, region_overlap, uncertainty_summary
from .model import Segmenter, normalized_entropy
from .preprocess import load_sequences, prepare_for_model, restore_to_input_grid


def save_nifti(arr: np.ndarray, affine: np.ndarray, path: Path, dtype) -> None:
    img = nib.Nifti1Image(arr.astype(dtype), affine)
    img.header.set_xyzt_units("mm")
    nib.save(img, str(path))


def segment_visit(paths: dict[str, str], out_dir: Path, segmenter: Segmenter,
                  atlas: Atlas | None = None, tta: bool = True) -> dict:
    # TODO: drop small disconnected blobs before measuring. On the test set a few
    # stray false positives far from the lesion account for the worst HD95 values.
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    vol = load_sequences(paths)
    x, info = prepare_for_model(vol, segmenter.config["spacing_mm"])
    probs = segmenter.predict_proba(x, tta=tta)
    # Upsample probabilities, not labels: taking the argmax at 1.5 mm and then
    # upsampling gives blocky edges in the 1 mm volume.
    probs_full = restore_to_input_grid(probs, info, order=1)
    probs_full[0][np.all(vol.data == 0, axis=0)] = 1.0  # interpolation smears some tumour probability past the skull strip
    label_map = probs_full.argmax(axis=0).astype(np.uint8)
    unc = normalized_entropy(probs_full / probs_full.sum(axis=0, keepdims=True))
    unc[np.all(vol.data == 0, axis=0)] = 0.0  # no uncertainty outside the brain

    # Re-save the inputs in RAS so the viewer's layers line up exactly with the mask.
    for i, s in enumerate(SEQUENCES):
        save_nifti(vol.data[i], vol.affine, out_dir / f"{s}.nii.gz", np.float32)
    save_nifti(label_map, vol.affine, out_dir / "mask_ai.nii.gz", np.uint8)
    save_nifti(unc, vol.affine, out_dir / "uncertainty.nii.gz", np.float32)

    result = {
        "volumes_ml": compute_volumes(label_map, vol.spacing),
        "regions": region_overlap(label_map, vol.affine, vol.spacing, atlas),
        "uncertainty": uncertainty_summary(unc, label_map),
        "voxel_spacing_mm": list(vol.spacing),
        "grid_shape": list(label_map.shape),
        "model": {"name": segmenter.config.get("name"),
                  "version": segmenter.config.get("version"),
                  "tta": tta},
        "runtime_s": round(time.time() - t0, 1),
        "device": str(segmenter.device),
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    return result


def measure_mask_file(mask_path: Path, atlas: Atlas | None = None) -> dict:
    img = nib.as_closest_canonical(nib.load(str(mask_path)))
    label_map = np.rint(np.asarray(img.dataobj)).astype(np.uint8)
    spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
    return {"volumes_ml": compute_volumes(label_map, spacing),
            "regions": region_overlap(label_map, img.affine, spacing, atlas)}
