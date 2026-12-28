"""Label scheme: 0 background, 1 NETC, 2 SNFH, 3 ET, 4 RC.

Same as BraTS 2024 post-treatment and MU-Glioma-Post, so masks from either
dataset can be used without remapping.
"""

from __future__ import annotations

import numpy as np

# value -> (key, full name, RGB color used in the app)
ATOMIC_LABELS: dict[int, tuple[str, str, tuple[int, int, int]]] = {
    1: ("NETC", "Non-enhancing tumor core", (255, 196, 0)),
    2: ("SNFH", "Surrounding FLAIR hyperintensity", (0, 200, 255)),
    3: ("ET", "Enhancing tissue", (255, 60, 90)),
    4: ("RC", "Resection cavity", (160, 120, 255)),
}

# composite key -> (full name, atomic label values it contains)
COMPOSITES: dict[str, tuple[str, tuple[int, ...]]] = {
    "TC": ("Tumor core (NETC + ET)", (1, 3)),
    "WT": ("Whole lesion (NETC + SNFH + ET)", (1, 2, 3)),
}

NUM_CLASSES = 5  # background + 4 atomic labels

# MRI sequence keys, in the channel order the model expects
SEQUENCES: tuple[str, ...] = ("t1", "t1c", "t2", "flair")


def region_mask(label_map: np.ndarray, key: str) -> np.ndarray:
    """Works for single labels ('ET') and composites ('WT', 'TC')."""
    for value, (k, _, _) in ATOMIC_LABELS.items():
        if k == key:
            return label_map == value
    if key in COMPOSITES:
        return np.isin(label_map, COMPOSITES[key][1])
    raise KeyError(f"Unknown region key: {key}")


def all_region_keys() -> list[str]:
    return [k for (k, _, _) in ATOMIC_LABELS.values()] + list(COMPOSITES)


def label_table() -> list[dict]:
    return [
        {"value": v, "key": k, "name": n, "color": list(c)}
        for v, (k, n, c) in ATOMIC_LABELS.items()
    ]
