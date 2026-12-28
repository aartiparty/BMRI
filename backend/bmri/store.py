"""Tiny file-based store: one folder per patient, one JSON file per patient.

Layout:
    store/<patient_id>/patient.json
    store/<patient_id>/<visit_id>/{t1,t1c,t2,flair}.nii.gz
    store/<patient_id>/<visit_id>/mask_ai.nii.gz       unedited model output
    store/<patient_id>/<visit_id>/mask_reviewed.nii.gz clinician-approved mask
    store/<patient_id>/<visit_id>/uncertainty.nii.gz

The unedited AI mask is never overwritten, so AI output and reviewer edits
can always be compared.
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

_lock = threading.Lock()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "", text)[:40] or uuid.uuid4().hex[:8]


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _file(self, pid: str) -> Path:
        return self.root / safe_id(pid) / "patient.json"

    def list_patients(self) -> list[dict]:
        out = []
        for f in sorted(self.root.glob("*/patient.json")):
            out.append(json.loads(f.read_text()))
        return out

    def get(self, pid: str) -> dict | None:
        f = self._file(pid)
        return json.loads(f.read_text()) if f.exists() else None

    def save(self, patient: dict) -> None:
        with _lock:
            f = self._file(patient["id"])
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(patient, indent=2))
            tmp.replace(f)

    def create_patient(self, label: str, notes: str = "") -> dict:
        pid = "P" + uuid.uuid4().hex[:6].upper()
        patient = {"id": pid, "label": label or pid, "notes": notes,
                   "created_at": now_iso(), "events": [], "visits": []}
        self.save(patient)
        return patient

    def visit_dir(self, pid: str, vid: str) -> Path:
        return self.root / safe_id(pid) / safe_id(vid)

    def update_visit(self, pid: str, vid: str, **fields) -> dict:
        with _lock:
            f = self._file(pid)
            patient = json.loads(f.read_text())
            for v in patient["visits"]:
                if v["id"] == vid:
                    v.update(fields)
                    break
            else:
                raise KeyError(vid)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(patient, indent=2))
            tmp.replace(f)
        return patient
