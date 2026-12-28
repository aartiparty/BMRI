"""Command-line tools.

    python -m bmri.cli segment --t1 a.nii.gz --t1c b.nii.gz --t2 c.nii.gz --flair d.nii.gz --out out/
    python -m bmri.cli export-demo --case-dir data/PatientID_0001 --patient-label "MU case 1" ...
    python -m bmri.cli dummy-model --out models/dummy.pt      (untrained, for testing only)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np

from .labels import SEQUENCES, label_table
from .measure import Atlas, compute_volumes, region_overlap


def _atlas(args) -> Atlas | None:
    if getattr(args, "atlas", None) and getattr(args, "atlas_names", None):
        return Atlas.load(args.atlas, args.atlas_names)
    return None


def cmd_segment(args) -> None:
    from .model import Segmenter
    from .pipeline import segment_visit

    seg = Segmenter.from_checkpoint(args.model)
    paths = {s: getattr(args, s) for s in SEQUENCES}
    res = segment_visit(paths, Path(args.out), seg, atlas=_atlas(args), tta=not args.no_tta)
    print(json.dumps(res["volumes_ml"], indent=2))
    print(f"Done in {res['runtime_s']} s on {res['device']}. Outputs in {args.out}")


def cmd_dummy(args) -> None:
    import torch

    from .model import DEFAULT_CONFIG, build_network

    cfg = {**DEFAULT_CONFIG, "version": "untrained-test", "channels": [8, 16, 32, 64]}
    torch.manual_seed(0)
    net = build_network(cfg)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "config": cfg}, args.out)
    print(f"Wrote untrained test model to {args.out} (outputs are meaningless)")


def cmd_export_demo(args) -> None:
    """Add one patient (several visits) to the frontend's static demo data.

    Each visit folder must contain t1/t1c/t2/flair NIfTI files plus a mask
    (and optionally uncertainty.nii.gz and result.json from `segment`).
    """
    demo = Path(args.demo_dir)
    demo.mkdir(parents=True, exist_ok=True)
    manifest_path = demo / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "dataset": args.dataset, "synthetic": args.synthetic,
        "labels": label_table(), "patients": []}
    manifest["dataset"] = args.dataset
    manifest["synthetic"] = args.synthetic
    atlas = _atlas(args)
    pid = args.patient_id
    patient = {"id": pid, "label": args.patient_label, "notes": args.notes,
               "events": json.loads(args.events) if args.events else [], "visits": []}
    for i, vdir in enumerate(args.visit_dirs):
        vdir = Path(vdir)
        vid = f"V{i + 1}"
        dest = demo / pid / vid
        dest.mkdir(parents=True, exist_ok=True)
        files = {}
        for s in SEQUENCES:
            src = next(vdir.glob(f"{s}.nii*"))
            shutil.copy(src, dest / f"{s}.nii.gz")
            files[s] = f"demo/{pid}/{vid}/{s}.nii.gz"
        mask_src = next((p for p in vdir.glob("mask_ai.nii*")), None) or next(vdir.glob("mask*.nii*"))
        shutil.copy(mask_src, dest / "mask_ai.nii.gz")
        files["mask_ai"] = f"demo/{pid}/{vid}/mask_ai.nii.gz"
        unc = next(vdir.glob("uncertainty.nii*"), None)
        if unc:
            shutil.copy(unc, dest / "uncertainty.nii.gz")
            files["uncertainty"] = f"demo/{pid}/{vid}/uncertainty.nii.gz"
        rj = vdir / "result.json"
        if rj.exists():
            ai = json.loads(rj.read_text())
        else:
            img = nib.as_closest_canonical(nib.load(str(dest / "mask_ai.nii.gz")))
            lm = np.rint(np.asarray(img.dataobj)).astype(np.uint8)
            sp = tuple(float(z) for z in img.header.get_zooms()[:3])
            ai = {"volumes_ml": compute_volumes(lm, sp),
                  "regions": region_overlap(lm, img.affine, sp, atlas),
                  "uncertainty": {}, "voxel_spacing_mm": list(sp),
                  "model": {"name": args.model_name, "version": args.model_version}}
        patient["visits"].append({
            "id": vid, "label": args.visit_labels[i] if args.visit_labels else f"Visit {i + 1}",
            "day": int(args.visit_days[i]) if args.visit_days else i * 90,
            "status": "ready", "files": files, "ai": ai, "review": None})
    manifest["patients"] = [p for p in manifest["patients"] if p["id"] != pid] + [patient]
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Exported {pid} with {len(patient['visits'])} visits to {demo}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="bmri")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("segment", help="Segment one visit")
    for q in SEQUENCES:
        s.add_argument(f"--{q}", required=True)
    s.add_argument("--model", default="models/bmri_model.pt")
    s.add_argument("--out", required=True)
    s.add_argument("--atlas")
    s.add_argument("--atlas-names")
    s.add_argument("--no-tta", action="store_true")
    s.set_defaults(func=cmd_segment)

    d = sub.add_parser("dummy-model", help="Write an untrained model for testing")
    d.add_argument("--out", default="models/dummy.pt")
    d.set_defaults(func=cmd_dummy)

    e = sub.add_parser("export-demo", help="Add a patient to the frontend demo data")
    e.add_argument("--demo-dir", default="../frontend/public/demo")
    e.add_argument("--patient-id", required=True)
    e.add_argument("--patient-label", required=True)
    e.add_argument("--notes", default="")
    e.add_argument("--events", default="", help='JSON list, e.g. [{"day":0,"label":"Surgery"}]')
    e.add_argument("--visit-dirs", nargs="+", required=True)
    e.add_argument("--visit-days", nargs="+")
    e.add_argument("--visit-labels", nargs="+")
    e.add_argument("--dataset", default="MU-Glioma-Post (TCIA, CC BY 4.0)")
    e.add_argument("--synthetic", action="store_true")
    e.add_argument("--model-name", default="BMRI ResUNet3D")
    e.add_argument("--model-version", default="")
    e.add_argument("--atlas")
    e.add_argument("--atlas-names")
    e.set_defaults(func=cmd_export_demo)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
