"""BMRI REST API (FastAPI).

Run from the backend folder:
    uvicorn bmri.api:app --reload --port 8000
"""

from __future__ import annotations

import os
import shutil
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .labels import SEQUENCES, label_table
from .measure import Atlas
from .pipeline import measure_mask_file, segment_visit
from .preprocess import InputError
from .store import Store, now_iso, safe_id

BACKEND_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.environ.get("BMRI_MODEL", BACKEND_DIR / "models" / "bmri_model.pt"))
ATLAS_PATH = Path(os.environ.get("BMRI_ATLAS", BACKEND_DIR / "atlas" / "atlas.nii.gz"))
ATLAS_NAMES = Path(os.environ.get("BMRI_ATLAS_NAMES", BACKEND_DIR / "atlas" / "atlas_labels.csv"))
STORE_DIR = Path(os.environ.get("BMRI_STORE", BACKEND_DIR / "store"))

@asynccontextmanager
async def lifespan(_app):
    load_resources()
    yield


app = FastAPI(title="BMRI API", version="2.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("BMRI_CORS", "http://localhost:5173,http://127.0.0.1:5173").split(","),
    allow_methods=["*"], allow_headers=["*"],
)

store = Store(STORE_DIR)
app.mount("/files", StaticFiles(directory=str(STORE_DIR)), name="files")

_state: dict = {"segmenter": None, "model_error": None, "atlas": None}


def load_resources() -> None:
    if MODEL_PATH.exists():
        try:
            from .model import Segmenter
            _state["segmenter"] = Segmenter.from_checkpoint(str(MODEL_PATH))
            _state["model_error"] = None
        except Exception as exc:  # pragma: no cover - shown in /api/health
            _state["model_error"] = f"Could not load model: {exc}"
    else:
        _state["model_error"] = f"No model file at {MODEL_PATH}"
    if ATLAS_PATH.exists() and ATLAS_NAMES.exists():
        _state["atlas"] = Atlas.load(ATLAS_PATH, ATLAS_NAMES)


def file_url(pid: str, vid: str, name: str) -> str:
    return f"/files/{safe_id(pid)}/{safe_id(vid)}/{name}"


@app.get("/api/health")
def health() -> dict:
    seg = _state["segmenter"]
    return {
        "ok": True,
        "model_loaded": seg is not None,
        "model": None if seg is None else {"name": seg.config.get("name"),
                                           "version": seg.config.get("version"),
                                           "device": str(seg.device)},
        "model_error": _state["model_error"],
        "atlas_loaded": _state["atlas"] is not None,
    }


@app.get("/api/labels")
def labels() -> list[dict]:
    return label_table()


class NewPatient(BaseModel):
    label: str
    notes: str = ""


class NewEvent(BaseModel):
    day: int
    label: str


@app.get("/api/patients")
def list_patients() -> list[dict]:
    return store.list_patients()


@app.post("/api/patients")
def create_patient(body: NewPatient) -> dict:
    return store.create_patient(body.label, body.notes)


@app.get("/api/patients/{pid}")
def get_patient(pid: str) -> dict:
    p = store.get(pid)
    if p is None:
        raise HTTPException(404, "Patient not found")
    return p


@app.post("/api/patients/{pid}/events")
def add_event(pid: str, body: NewEvent) -> dict:
    p = get_patient(pid)
    p["events"].append({"day": body.day, "label": body.label})
    p["events"].sort(key=lambda e: e["day"])
    store.save(p)
    return p


def _run_segmentation(pid: str, vid: str, paths: dict[str, str]) -> None:
    seg = _state["segmenter"]
    out_dir = store.visit_dir(pid, vid)
    try:
        result = segment_visit(paths, out_dir, seg, atlas=_state["atlas"])
        files = {s: file_url(pid, vid, f"{s}.nii.gz") for s in SEQUENCES}
        files["mask_ai"] = file_url(pid, vid, "mask_ai.nii.gz")
        files["uncertainty"] = file_url(pid, vid, "uncertainty.nii.gz")
        store.update_visit(pid, vid, status="ready", files=files, ai=result)
        shutil.rmtree(out_dir / "uploads", ignore_errors=True)
    except InputError as exc:
        store.update_visit(pid, vid, status="failed", error=str(exc))
    except Exception as exc:  # pragma: no cover
        traceback.print_exc()
        store.update_visit(pid, vid, status="failed", error=f"Processing error: {exc}")


@app.post("/api/patients/{pid}/visits")
async def add_visit(
    pid: str,
    background: BackgroundTasks,
    day: int = Form(...),
    label: str = Form(""),
    t1: UploadFile = File(...),
    t1c: UploadFile = File(...),
    t2: UploadFile = File(...),
    flair: UploadFile = File(...),
) -> dict:
    p = get_patient(pid)
    if _state["segmenter"] is None:
        raise HTTPException(503, _state["model_error"] or "Model not loaded")
    vid = "V" + uuid.uuid4().hex[:6].upper()
    up_dir = store.visit_dir(pid, vid) / "uploads"
    up_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, upload in {"t1": t1, "t1c": t1c, "t2": t2, "flair": flair}.items():
        name = upload.filename or ""
        ext = ".nii.gz" if name.endswith(".gz") else ".nii"
        dest = up_dir / f"{key}{ext}"
        with dest.open("wb") as fh:
            shutil.copyfileobj(upload.file, fh)
        paths[key] = str(dest)
    visit = {"id": vid, "label": label or f"Day {day}", "day": day,
             "status": "processing", "created_at": now_iso(),
             "files": {}, "ai": None, "review": None}
    p["visits"].append(visit)
    p["visits"].sort(key=lambda v: v["day"])
    store.save(p)
    background.add_task(_run_segmentation, pid, vid, paths)
    return visit


@app.post("/api/patients/{pid}/visits/{vid}/review")
async def review_visit(
    pid: str, vid: str,
    reviewer: str = Form(...),
    decision: str = Form(...),  # "approved" (AI mask as-is) or "edited"
    notes: str = Form(""),
    mask: UploadFile | None = File(None),
) -> dict:
    if decision not in ("approved", "edited"):
        raise HTTPException(400, "decision must be 'approved' or 'edited'")
    if not reviewer.strip():
        raise HTTPException(400, "Reviewer name is required for sign-off")
    p = get_patient(pid)
    visit = next((v for v in p["visits"] if v["id"] == vid), None)
    if visit is None or visit.get("status") != "ready":
        raise HTTPException(404, "Visit not found or not ready")
    vdir = store.visit_dir(pid, vid)
    reviewed = vdir / "mask_reviewed.nii"
    if decision == "edited":
        if mask is None:
            raise HTTPException(400, "An edited mask must be uploaded")
        with reviewed.open("wb") as fh:
            shutil.copyfileobj(mask.file, fh)
    else:
        reviewed = vdir / "mask_ai.nii.gz"
    measured = measure_mask_file(reviewed, _state["atlas"])
    review = {"decision": decision, "reviewer": reviewer.strip(), "notes": notes,
              "signed_at": now_iso(), **measured}
    files = dict(visit.get("files", {}))
    files["mask_reviewed"] = file_url(pid, vid, reviewed.name)
    history = visit.get("review_history", []) + ([visit["review"]] if visit.get("review") else [])
    p = store.update_visit(pid, vid, review=review, files=files, review_history=history)
    return p


@app.delete("/api/patients/{pid}/visits/{vid}")
def delete_visit(pid: str, vid: str, reviewer: str, reason: str) -> dict:
    """Soft delete: the visit is hidden but kept, with who removed it and why."""
    if not reviewer.strip() or not reason.strip():
        raise HTTPException(400, "Reviewer and reason are required")
    get_patient(pid)
    return store.update_visit(pid, vid, deleted={"by": reviewer, "reason": reason,
                                                 "at": now_iso()})
