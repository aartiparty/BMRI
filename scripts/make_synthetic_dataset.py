"""Generate a SYNTHETIC brain-phantom dataset for development and testing.

These are not real patients. The phantom mimics the folder layout of
MU-Glioma-Post (PatientID_XXXX/Timepoint_N/...) so the data-preparation,
training and app code can be tested before the real data is downloaded.

    python scripts/make_synthetic_dataset.py --out synthetic_data --patients 6 --timepoints 3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage


def ellipsoid(shape, center, radii):
    g = np.indices(shape).astype(np.float32)
    d = sum(((g[i] - center[i]) / radii[i]) ** 2 for i in range(3))
    return d


def smooth_noise(rng, shape, sigma):
    return ndimage.gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma)


def make_case(rng, shape, n_tp, spacing):
    c = np.array(shape) / 2
    brain_d = ellipsoid(shape, c, np.array(shape) * np.array([0.40, 0.44, 0.40]))
    brain = brain_d <= 1
    wm = brain_d <= 0.55
    vent = (ellipsoid(shape, c + [-6, 0, 4], [4, 14, 5]) <= 1) | (ellipsoid(shape, c + [6, 0, 4], [4, 14, 5]) <= 1)
    tissue = np.where(brain, np.where(wm, 2, 1), 0)  # 1 grey, 2 white
    tissue[vent & brain] = 3  # CSF

    # tumour location: one hemisphere, random lobe
    side = rng.choice([-1, 1])
    tc = c + np.array([side * rng.uniform(12, 22), rng.uniform(-25, 20), rng.uniform(-5, 15)])
    r0 = rng.uniform(7, 10)
    cases = []
    for t in range(n_tp):
        lab = np.zeros(shape, np.uint8)
        # timepoint 0: residual tumour after surgery; later timepoints evolve
        growth = 1.0 + 0.18 * t * rng.uniform(0.6, 1.4)
        jitter = smooth_noise(rng, shape, 4) * 0.25
        d = ellipsoid(shape, tc, [r0 * growth] * 3) + jitter
        edema = (ellipsoid(shape, tc, [r0 * growth * 2.1] * 3) + jitter * 1.5) <= 1
        lab[edema & brain] = 2
        lab[(d <= 1.0) & brain] = 3          # enhancing rim
        lab[(d <= 0.45) & brain] = 1         # non-enhancing core
        cav = ellipsoid(shape, tc + [side * 4, 6, 0], [6, 7, 5]) <= 1
        lab[cav & brain] = 4                 # resection cavity
        img = {}
        noise = lambda s: smooth_noise(rng, shape, 0.7) * s
        base = {"t1": [0, 0.55, 0.8, 0.15], "t1c": [0, 0.55, 0.8, 0.15],
                "t2": [0, 0.6, 0.45, 1.0], "flair": [0, 0.6, 0.5, 0.1]}
        for seq, vals in base.items():
            v = np.take(vals, tissue).astype(np.float32)
            if seq in ("t2", "flair"):
                v[lab == 2] = 0.9 if seq == "flair" else 0.85
                v[lab == 1] = 0.8
            if seq == "t1":
                v[lab > 0] = 0.4
            if seq == "t1c":
                v[lab == 2] = 0.45
                v[lab == 3] = 1.1
                v[lab == 1] = 0.3
            v[lab == 4] = {"t1": 0.12, "t1c": 0.12, "t2": 1.0, "flair": 0.12}[seq]
            v = ndimage.gaussian_filter(v, 0.6) + noise(0.04)
            v *= 1 + smooth_noise(rng, shape, 12) * 0.5  # bias field
            v[~brain] = 0
            img[seq] = np.clip(v, 0, None) * 1000
        cases.append((img, lab))
    return cases


def synthetic_atlas(shape):
    """Coarse SYNTHETIC parcellation: hemisphere x front/middle/back x upper/lower."""
    c = np.array(shape) / 2
    g = np.indices(shape)
    brain = ellipsoid(shape, c, np.array(shape) * np.array([0.40, 0.44, 0.40])) <= 1
    lr = (g[0] >= c[0]).astype(int)              # 0 = right (RAS: low x), 1 = left
    ap = np.digitize(g[1], [c[1] - shape[1] * 0.12, c[1] + shape[1] * 0.12])  # 0 post,1 mid,2 ant
    si = (g[2] >= c[2]).astype(int)
    lab = 1 + lr * 6 + ap * 2 + si
    lab[~brain] = 0
    names = {}
    for l in range(2):
        for a, an in enumerate(["posterior", "middle", "anterior"]):
            for s, sn in enumerate(["lower", "upper"]):
                names[1 + l * 6 + a * 2 + s] = f"{'Left' if l else 'Right'} {an} {sn} region (synthetic)"
    return lab.astype(np.int16), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic_data")
    ap.add_argument("--patients", type=int, default=6)
    ap.add_argument("--timepoints", type=int, default=3)
    ap.add_argument("--shape", type=int, nargs=3, default=[96, 112, 88])
    ap.add_argument("--spacing", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    sp = a.spacing
    affine = np.diag([sp, sp, sp, 1.0])
    affine[:3, 3] = -np.array(a.shape) * sp / 2
    for p in range(a.patients):
        pid = f"PatientID_{p + 1:04d}"
        for t, (img, lab) in enumerate(make_case(rng, tuple(a.shape), a.timepoints, sp)):
            d = out / pid / f"Timepoint_{t + 1}"
            d.mkdir(parents=True, exist_ok=True)
            for seq, arr in img.items():
                nib.save(nib.Nifti1Image(arr.astype(np.float32), affine),
                         str(d / f"{pid}_Timepoint_{t + 1}_{seq}.nii.gz"))
            nib.save(nib.Nifti1Image(lab, affine), str(d / f"{pid}_Timepoint_{t + 1}_tumorMask.nii.gz"))
    atl, names = synthetic_atlas(tuple(a.shape))
    nib.save(nib.Nifti1Image(atl, affine), str(out / "synthetic_atlas.nii.gz"))
    with open(out / "synthetic_atlas_labels.csv", "w") as fh:
        fh.write("id,name\n")
        for k, v in names.items():
            fh.write(f"{k},{v}\n")
    print(f"Wrote {a.patients} synthetic patients x {a.timepoints} timepoints to {out}")


if __name__ == "__main__":
    main()
