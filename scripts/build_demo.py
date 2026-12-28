"""Build the web app's demo data from real MU-Glioma-Post test-set patients.

For each chosen patient this script segments every timepoint with the trained
model, adds the expert reference outline for comparison, takes scan days and
treatment events from the TCIA clinical spreadsheet, and writes everything to
frontend/public/demo (replacing what is there).

Run from the repo root on your Mac:

    python scripts/build_demo.py \
        --raw "/path/to/MU-Glioma-Post" \
        --clinical "/path/to/MU-Glioma-Post_ClinicalData-July2025.xlsx" \
        --splits runs/splits.json \
        --patients PatientID_0097 PatientID_0065 PatientID_0034

Only test-split patients are accepted, so the demo never shows a patient the
model trained on.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))
from bmri.labels import SEQUENCES, all_region_keys, label_table, region_mask  # noqa: E402
from bmri.measure import (Atlas, compute_volumes, region_overlap,  # noqa: E402
                          uncertainty_summary)
from bmri.model import Segmenter, normalized_entropy  # noqa: E402
from bmri.preprocess import (brain_bbox, load_sequences, prepare_for_model,  # noqa: E402
                             restore_to_input_grid)
from prepare_dataset import index_raw  # noqa: E402

DICE_REGIONS = ["WT", "TC", "ET", "NETC", "SNFH", "RC"]
IDH_TEXT = {0: "IDH1 wildtype", 1: "IDH1-mutant", 2: "IDH1 status unknown"}


def dice(a: np.ndarray, b: np.ndarray) -> float | None:
    sa, sb = int(a.sum()), int(b.sum())
    if sa == 0 and sb == 0:
        return None  # region absent in both: not scored
    return round(2.0 * int((a & b).sum()) / (sa + sb), 3)


def tp_number(tp: str) -> int:
    return int("".join(ch for ch in tp if ch.isdigit()) or 0)


def clinical_table(path: str | None):
    if not path:
        return None
    import pandas as pd

    df = pd.read_excel(path, sheet_name="MU Glioma Post")
    df.columns = [str(c).strip() for c in df.columns]
    return df.set_index("Patient_ID")


def _num(row, col):
    try:
        v = float(row[col])
        return None if np.isnan(v) else v
    except (KeyError, TypeError, ValueError):
        return None


def patient_meta(clin, pid: str) -> tuple[dict, list[dict], dict[int, int]]:
    """Notes, treatment events and timepoint -> day mapping from the spreadsheet."""
    if clin is None or pid not in clin.index:
        return {}, [], {}
    row = clin.loc[pid]
    days = {}
    ordinals = ["1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th"]
    for i, o in enumerate(ordinals, 1):
        d = _num(row, f"Number of Days from Diagnosis to {o} MRI (Timepoint_{i})")
        if d is not None:
            days[i] = int(d)
    events = []
    for col, label in [
        ("Number of days from Diagnosis to First surgery or procedure", "Surgery"),
        ("Number of days from Diagnosis to Radiation Therapy Start date", "Radiotherapy starts"),
        ("Number of days from Diagnosis to Radiation Therapy end date", "Radiotherapy ends"),
        ("Number of days from Diagnosis to date of First Progression", "Progression recorded"),
    ]:
        d = _num(row, col)
        if d is not None:
            events.append({"day": int(d), "label": label})
    try:
        idh = IDH_TEXT.get(int(row["IDH1 mutation"]), "IDH1 status unknown")
    except (KeyError, TypeError, ValueError):
        idh = "IDH1 status unknown"
    meta = {
        "diagnosis": str(row.get("Primary Diagnosis", "")).strip(),
        "grade": str(row.get("Grade of Primary Brain Tumor", "")).strip(),
        "idh": idh,
    }
    return meta, sorted(events, key=lambda e: e["day"]), days


def crop_box(vol_data: np.ndarray, margin: int = 4):
    return brain_bbox(vol_data, margin=margin)


def save(arr, affine, path, dtype, slope: float | None = None):
    img = nib.Nifti1Image(arr.astype(dtype), affine)
    img.header.set_xyzt_units("mm")
    if slope is not None:
        img.header.set_slope_inter(slope, 0.0)
    nib.save(img, str(path))


def to_int16(ch: np.ndarray) -> np.ndarray:
    """Rescale one MRI channel to 0-2000 (int16) for small, fast-loading files."""
    brain = ch != 0
    if not brain.any():
        return np.zeros(ch.shape, np.int16)
    lo, hi = np.percentile(ch[brain], [0.5, 99.8])
    out = np.clip((ch - lo) / max(hi - lo, 1e-6), 0, 1) * 2000
    out[~brain] = 0
    return out.astype(np.int16)


def process_visit(case: dict, seg: Segmenter, atlas: Atlas | None, out_dir: Path) -> dict:
    t0 = time.time()
    vol = load_sequences({s: case[s] for s in SEQUENCES})
    x, info = prepare_for_model(vol, seg.config["spacing_mm"])
    probs = restore_to_input_grid(seg.predict_proba(x, tta=True), info, order=1)
    outside = np.all(vol.data == 0, axis=0)
    probs[0][outside] = 1.0
    ai = probs.argmax(0).astype(np.uint8)
    unc = normalized_entropy(probs / probs.sum(0, keepdims=True))
    unc[outside] = 0
    ref = np.rint(np.asarray(nib.as_closest_canonical(nib.load(case["seg"])).dataobj)).astype(np.uint8)
    runtime = round(time.time() - t0, 1)

    # crop every layer to the brain so files stay small; adjust the affine to match
    box = crop_box(vol.data)
    start = np.array([b.start for b in box])
    affine = vol.affine.copy()
    affine[:3, 3] = vol.affine[:3, :3] @ start + vol.affine[:3, 3]
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(SEQUENCES):
        save(to_int16(vol.data[i][box]), affine, out_dir / f"{s}.nii.gz", np.int16)
    save(ai[box], affine, out_dir / "mask_ai.nii.gz", np.uint8)
    save(ref[box], affine, out_dir / "mask_ref.nii.gz", np.uint8)
    save(np.rint(unc[box] * 255), affine, out_dir / "uncertainty.nii.gz", np.uint8, slope=1 / 255)

    sp = vol.spacing
    return {
        "ai": {
            "volumes_ml": compute_volumes(ai, sp),
            "regions": region_overlap(ai, vol.affine, sp, atlas),
            "uncertainty": uncertainty_summary(unc, ai),
            "voxel_spacing_mm": list(sp),
            "model": {"name": seg.config.get("name"), "version": seg.config.get("version"), "tta": True},
            "runtime_s": runtime,
            "device": str(seg.device),
        },
        "reference": {
            "source": "Neuroradiologist-refined outline (MU-Glioma-Post)",
            "volumes_ml": compute_volumes(ref, sp),
            "dice": {k: dice(region_mask(ai, k), region_mask(ref, k)) for k in DICE_REGIONS},
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder containing PatientID_* folders")
    ap.add_argument("--patients", nargs="+", required=True)
    ap.add_argument("--splits", required=True, help="splits.json from the training run")
    ap.add_argument("--clinical", help="MU-Glioma-Post clinical XLSX (scan days, treatment)")
    ap.add_argument("--model", default=str(ROOT / "backend" / "models" / "bmri_model.pt"))
    ap.add_argument("--atlas")
    ap.add_argument("--atlas-names")
    ap.add_argument("--demo-dir", default=str(ROOT / "frontend" / "public" / "demo"))
    ap.add_argument("--keep-existing", action="store_true", help="don't delete current demo data")
    a = ap.parse_args()

    splits = json.loads(Path(a.splits).read_text())
    bad = [p for p in a.patients if splits.get(p) != "test"]
    if bad:
        sys.exit(f"Not test-split patients (the model may have trained on them): {bad}")

    cases, _ = index_raw(Path(a.raw).expanduser())
    by_patient: dict[str, list[dict]] = {}
    for c in cases:
        by_patient.setdefault(c["patient"], []).append(c)
    missing = [p for p in a.patients if p not in by_patient]
    if missing:
        sys.exit(f"No complete timepoints found for {missing} in {a.raw}")

    seg = Segmenter.from_checkpoint(a.model)
    print(f"Model {seg.config.get('name')} {seg.config.get('version')} on {seg.device}")
    atlas = Atlas.load(a.atlas, a.atlas_names) if a.atlas and a.atlas_names else None
    clin = clinical_table(a.clinical)

    demo = Path(a.demo_dir)
    if demo.exists() and not a.keep_existing:
        shutil.rmtree(demo)
    demo.mkdir(parents=True, exist_ok=True)
    manifest_path = demo / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"patients": []}
    manifest.update({
        "dataset": "MU-Glioma-Post (The Cancer Imaging Archive, CC BY 4.0), held-out test patients",
        "synthetic": False,
        "labels": label_table(),
        "has_reference": True,
    })

    for pid in a.patients:
        meta, events, days = patient_meta(clin, pid)
        short = pid.replace("PatientID_", "")
        notes = ", ".join(x for x in [
            f"Recorded diagnosis: {meta['diagnosis']} (grade {meta['grade']})" if meta.get("diagnosis") else "",
            meta.get("idh", ""),
            "test-set patient, never seen in training",
        ] if x)
        patient = {"id": f"MU{short}", "label": f"MU patient {short}", "notes": notes,
                   "meta": meta, "events": events, "visits": []}
        tps = sorted(by_patient[pid], key=lambda c: tp_number(c["timepoint"]))
        for c in tps:
            n = tp_number(c["timepoint"])
            vid = f"T{n}"
            print(f"  {pid} {c['timepoint']} ...", end="", flush=True)
            res = process_visit(c, seg, atlas, demo / patient["id"] / vid)
            day = days.get(n, (n - 1) * 90)
            files = {s: f"demo/{patient['id']}/{vid}/{s}.nii.gz" for s in SEQUENCES}
            files.update({k: f"demo/{patient['id']}/{vid}/{k}.nii.gz"
                          for k in ("mask_ai", "mask_ref", "uncertainty")})
            patient["visits"].append({
                "id": vid, "label": f"MRI {n}", "day": day, "status": "ready",
                "files": files, "ai": res["ai"], "reference": res["reference"], "review": None})
            print(f" WT Dice {res['reference']['dice']['WT']}, {res['ai']['runtime_s']} s")
        patient["visits"].sort(key=lambda v: v["day"])
        manifest["patients"] = [p for p in manifest["patients"] if p["id"] != patient["id"]] + [patient]

    manifest_path.write_text(json.dumps(manifest, indent=2))
    size = sum(f.stat().st_size for f in demo.rglob("*") if f.is_file()) / 1e6
    print(f"Demo written to {demo} ({size:.0f} MB). Regions measured: {all_region_keys()}")


if __name__ == "__main__":
    main()
