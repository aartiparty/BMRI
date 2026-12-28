"""Convert raw MU-Glioma-Post folders into a compact training cache.

Run this on your Mac (not in Colab). It shrinks ~11 GB of NIfTI files to a
few GB that fit in Google Drive:
    - per-channel z-score normalisation inside the brain
    - resampling to the model's voxel size (default 1.5 mm)
    - cropping to the brain bounding box
    - float16 storage, compressed

    python scripts/prepare_dataset.py --raw ~/Downloads/MU-Glioma-Post --out ~/BMRI_cache

Check the file matching first with --dry-run. If a sequence isn't
recognised, adjust PATTERNS below.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from bmri.labels import SEQUENCES, all_region_keys  # noqa: E402
from bmri.measure import compute_volumes  # noqa: E402
from bmri.preprocess import brain_bbox, load_sequences, resample, zscore_nonzero  # noqa: E402

# Checked in this order against the lower-case file name (without .nii/.nii.gz).
PATTERNS: list[tuple[str, str]] = [
    ("seg", r"(seg|mask|label)"),
    ("flair", r"(flair|t2f)"),          # BraTS 2023+ names FLAIR "t2f"
    ("t1c", r"(t1c|t1ce|t1gd|t1[_-]?post|t1[_-]?contrast|t1[_-]?gad)"),
    ("t2", r"(t2w|t2)"),
    ("t1", r"(t1n|t1)"),                # "t1n" = native (pre-contrast) T1
]


def classify(path: Path) -> str | None:
    stem = path.name.lower().replace(".nii.gz", "").replace(".nii", "")
    for key, pat in PATTERNS:
        if re.search(pat, stem):
            return key
    return None


def index_raw(raw: Path) -> tuple[list[dict], list[str]]:
    cases, problems = [], []
    for tp_dir in sorted(raw.glob("*/*")):
        if not tp_dir.is_dir():
            continue
        files = sorted(list(tp_dir.glob("*.nii")) + list(tp_dir.glob("*.nii.gz")))
        found: dict[str, list[Path]] = {}
        for f in files:
            k = classify(f)
            if k:
                found.setdefault(k, []).append(f)
        need = list(SEQUENCES) + ["seg"]
        missing = [k for k in need if k not in found]
        dupes = [k for k in need if len(found.get(k, [])) > 1]
        rel = f"{tp_dir.parent.name}/{tp_dir.name}"
        if missing or dupes:
            problems.append(f"{rel}: missing={missing} duplicates={dupes} files={[f.name for f in files]}")
            continue
        cases.append({"patient": tp_dir.parent.name, "timepoint": tp_dir.name,
                      **{k: str(found[k][0]) for k in need}})
    return cases, problems


def process(case: dict, out: Path, spacing: list[float]) -> dict:
    vol = load_sequences({s: case[s] for s in SEQUENCES})
    seg_img = nib.as_closest_canonical(nib.load(case["seg"]))
    seg = np.rint(np.asarray(seg_img.dataobj)).astype(np.uint8)
    if seg.shape != vol.data.shape[1:]:
        raise ValueError(f"mask shape {seg.shape} != image shape {vol.data.shape[1:]}")
    native_vol = compute_volumes(seg, vol.spacing)
    img = resample(zscore_nonzero(vol.data), vol.spacing, spacing, order=1)
    lab = resample(seg, vol.spacing, spacing, order=0)
    bbox = brain_bbox(img)
    img, lab = img[(slice(None),) + bbox], lab[bbox]
    name = f"{case['patient']}__{case['timepoint']}.npz"
    np.savez_compressed(out / name, image=img.astype(np.float16), label=lab.astype(np.uint8))
    return {"file": name, "patient": case["patient"], "timepoint": case["timepoint"],
            "shape": "x".join(map(str, lab.shape)),
            "native_spacing": "x".join(f"{s:.2f}" for s in vol.spacing),
            **{f"gt_{k}_ml": v for k, v in native_vol.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder containing PatientID_* folders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--spacing", type=float, nargs=3, default=[1.5, 1.5, 1.5])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    raw, out = Path(a.raw).expanduser(), Path(a.out).expanduser()
    cases, problems = index_raw(raw)
    print(f"Found {len(cases)} complete timepoints from "
          f"{len({c['patient'] for c in cases})} patients; {len(problems)} skipped.")
    for p in problems[:15]:
        print("  SKIPPED", p)
    if cases:
        print("Example match:", {k: Path(v).name for k, v in cases[0].items()
                                 if k not in ('patient', 'timepoint')})
    if cases:
        seg = np.rint(np.asarray(nib.load(cases[0]["seg"]).dataobj)).astype(np.int32)
        vals, counts = np.unique(seg, return_counts=True)
        print("Label values in first mask (value: voxels):",
              {int(v): int(c) for v, c in zip(vals, counts)})
        print("Expected values: 0 background, 1 NETC, 2 SNFH, 3 ET, 4 RC")
    if a.dry_run or not cases:
        return
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(process, c, out, a.spacing): c for c in cases}
        for i, f in enumerate(as_completed(futs), 1):
            c = futs[f]
            try:
                rows.append(f.result())
            except Exception as exc:
                print(f"  FAILED {c['patient']}/{c['timepoint']}: {exc}")
            if i % 25 == 0 or i == len(cases):
                print(f"  {i}/{len(cases)} done")
    rows.sort(key=lambda r: (r["patient"], r["timepoint"]))
    with open(out / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "skipped.txt", "w") as fh:
        fh.write("\n".join(problems))
    size = sum(p.stat().st_size for p in out.glob("*.npz")) / 1e9
    print(f"Wrote {len(rows)} cases ({size:.2f} GB) to {out}. Regions: {all_region_keys()}")


if __name__ == "__main__":
    main()
