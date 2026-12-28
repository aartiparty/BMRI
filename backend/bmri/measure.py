"""Volumes, brain-region overlap and uncertainty summaries for one mask."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from .labels import all_region_keys, region_mask


def voxel_volume_ml(spacing) -> float:
    return float(np.prod(spacing)) / 1000.0


def compute_volumes(label_map: np.ndarray, spacing) -> dict[str, float]:
    vml = voxel_volume_ml(spacing)
    return {k: round(float(region_mask(label_map, k).sum()) * vml, 3)
            for k in all_region_keys()}


def uncertainty_summary(uncertainty: np.ndarray, label_map: np.ndarray) -> dict:
    # Boundary uncertainty is the more useful number: most disagreement is at the
    # lesion edge, which is also where reviewers make most of their corrections.
    lesion = label_map > 0
    if not lesion.any():
        return {"mean_in_lesion": None, "mean_at_boundary": None,
                "high_uncertainty_ml_fraction": None}
    boundary = lesion ^ ndimage.binary_erosion(lesion, iterations=1)
    near = ndimage.binary_dilation(lesion, iterations=3)
    return {
        "mean_in_lesion": round(float(uncertainty[lesion].mean()), 4),
        "mean_at_boundary": round(float(uncertainty[boundary].mean()), 4),
        # fraction of the lesion's neighbourhood where the model is quite unsure
        "high_uncertainty_ml_fraction": round(float((uncertainty[near] > 0.5).mean()), 4),
    }


@dataclass
class Atlas:
    labels: np.ndarray
    affine: np.ndarray
    names: dict[int, str]

    @classmethod
    def load(cls, image_path: str | Path, names_path: str | Path) -> "Atlas":
        img = nib.as_closest_canonical(nib.load(str(image_path)))
        names: dict[int, str] = {}
        with open(names_path, newline="") as fh:
            sample = fh.read(2048)
            fh.seek(0)
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t ")
            for row in csv.reader(fh, dialect):
                row = [c for c in row if c.strip()]
                if len(row) >= 2 and row[0].strip().isdigit():
                    names[int(row[0])] = " ".join(row[1:]).strip()
        return cls(np.asarray(img.dataobj).astype(np.int32), img.affine, names)

    def on_grid(self, shape, affine) -> np.ndarray:
        # Nearest neighbour, so region IDs never get averaged into IDs that don't exist.
        if tuple(shape) == self.labels.shape and np.allclose(affine, self.affine, atol=1e-2):
            return self.labels
        # map each target voxel to atlas voxel coordinates
        m = np.linalg.inv(self.affine) @ affine
        coords = np.indices(shape).reshape(3, -1)
        coords = m[:3, :3] @ coords + m[:3, 3:4]
        out = ndimage.map_coordinates(self.labels, coords, order=0, mode="constant", cval=0)
        return out.reshape(shape).astype(np.int32)


def region_overlap(label_map: np.ndarray, affine: np.ndarray, spacing, atlas: Atlas | None,
                   top: int = 8) -> list[dict]:
    # Approximate by nature: tumours distort anatomy, and the atlas is an average brain.
    if atlas is None:
        return []
    parc = atlas.on_grid(label_map.shape, affine)
    vml = voxel_volume_ml(spacing)
    wt = region_mask(label_map, "WT")
    et = region_mask(label_map, "ET")
    total = wt.sum()
    if total == 0:
        return []
    ids, counts = np.unique(parc[wt], return_counts=True)
    rows = []
    for rid, cnt in sorted(zip(ids, counts), key=lambda t: -t[1]):
        if rid == 0:
            continue
        region_vox = (parc == rid).sum()
        rows.append({
            "id": int(rid),
            "name": atlas.names.get(int(rid), f"Region {rid}"),
            "lesion_ml": round(float(cnt) * vml, 2),
            "pct_of_lesion": round(100.0 * float(cnt) / float(total), 1),
            "pct_of_region": round(100.0 * float(cnt) / float(region_vox), 1) if region_vox else None,
            "enhancing_ml": round(float((et & (parc == rid)).sum()) * vml, 2),
        })
    outside = int((parc[wt] == 0).sum())
    rows = rows[:top]
    if outside:
        rows.append({"id": 0, "name": "Outside labelled atlas regions",
                     "lesion_ml": round(outside * vml, 2),
                     "pct_of_lesion": round(100.0 * outside / float(total), 1),
                     "pct_of_region": None, "enhancing_ml": None})
    return rows
