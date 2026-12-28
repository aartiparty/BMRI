"""Tests for BMRI core functions and the API, using a synthetic phantom.

Run from the backend folder:  python -m pytest -q
"""

from __future__ import annotations

import importlib
import io
import os
import subprocess
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from bmri.labels import region_mask  # noqa: E402
from bmri.measure import compute_volumes  # noqa: E402
from bmri.preprocess import prepare_for_model, restore_to_input_grid, Volume4  # noqa: E402


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    out = tmp_path_factory.mktemp("syn")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic_dataset.py"),
                    "--out", str(out), "--patients", "1", "--timepoints", "2",
                    "--shape", "48", "56", "44", "--spacing", "3"], check=True)
    return out


@pytest.fixture(scope="session")
def dummy_model(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "dummy.pt"
    subprocess.run([sys.executable, "-m", "bmri.cli", "dummy-model", "--out", str(path)],
                   check=True, cwd=ROOT / "backend")
    return path


def test_composites_and_volumes():
    lab = np.zeros((10, 10, 10), np.uint8)
    lab[0, 0, :4] = 1   # NETC
    lab[1, 0, :3] = 2   # SNFH
    lab[2, 0, :2] = 3   # ET
    lab[3, 0, :1] = 4   # RC
    assert region_mask(lab, "TC").sum() == 6
    assert region_mask(lab, "WT").sum() == 9
    v = compute_volumes(lab, (2.0, 2.0, 2.0))  # 8 mm3 per voxel
    assert v["WT"] == pytest.approx(9 * 8 / 1000)
    assert v["RC"] == pytest.approx(8 / 1000)


def test_preprocess_roundtrip():
    rng = np.random.default_rng(0)
    data = np.zeros((4, 40, 44, 36), np.float32)
    data[:, 5:35, 6:40, 4:30] = rng.random((4, 30, 34, 26)) + 1
    vol = Volume4(data=data, affine=np.eye(4), spacing=(1.0, 1.0, 1.0))
    x, info = prepare_for_model(vol, [1.5, 1.5, 1.5])
    assert x.shape[0] == 4 and x.shape[1] < 40
    back = restore_to_input_grid(np.ones((2,) + x.shape[1:], np.float32), info, order=1)
    assert back.shape == (2, 40, 44, 36)


@pytest.fixture()
def client(tmp_path, dummy_model, monkeypatch):
    monkeypatch.setenv("BMRI_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("BMRI_MODEL", str(dummy_model))
    import bmri.api as api
    importlib.reload(api)
    from fastapi.testclient import TestClient
    with TestClient(api.app) as c:
        yield c


def _upload(client, pid, synthetic, tp, day):
    d = synthetic / "PatientID_0001" / f"Timepoint_{tp}"
    files = {s: (f"{s}.nii.gz", open(next(d.glob(f"*_{s}.nii.gz")), "rb"), "application/gzip")
             for s in ("t1", "t1c", "t2", "flair")}
    r = client.post(f"/api/patients/{pid}/visits", data={"day": str(day), "label": f"TP{tp}"},
                    files=files)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def test_api_full_workflow(client, synthetic):
    h = client.get("/api/health").json()
    assert h["model_loaded"] is True
    pid = client.post("/api/patients", json={"label": "Synthetic 1"}).json()["id"]
    client.post(f"/api/patients/{pid}/events", json={"day": 0, "label": "Surgery"})
    vid = _upload(client, pid, synthetic, 1, 30)
    for _ in range(120):
        v = next(v for v in client.get(f"/api/patients/{pid}").json()["visits"] if v["id"] == vid)
        if v["status"] != "processing":
            break
        time.sleep(0.5)
    assert v["status"] == "ready", v.get("error")
    assert set(v["ai"]["volumes_ml"]) >= {"WT", "TC", "ET", "RC"}
    assert client.get(v["files"]["mask_ai"]).status_code == 200

    # reviewer approves without edits
    r = client.post(f"/api/patients/{pid}/visits/{vid}/review",
                    data={"reviewer": "Dr Test", "decision": "approved"})
    assert r.status_code == 200
    # reviewer edits: upload a mask with 10 ET voxels
    ref = nib.load(str(Path(os.environ["BMRI_STORE"]) / pid / vid / "mask_ai.nii.gz"))
    edited = np.zeros(ref.shape, np.uint8)
    edited[10, 10, 10:20] = 3
    buf = io.BytesIO(nib.Nifti1Image(edited, ref.affine).to_bytes())
    r = client.post(f"/api/patients/{pid}/visits/{vid}/review",
                    data={"reviewer": "Dr Test", "decision": "edited", "notes": "fixed rim"},
                    files={"mask": ("edit.nii", buf, "application/octet-stream")})
    assert r.status_code == 200, r.text
    visit = next(v for v in r.json()["visits"] if v["id"] == vid)
    vox_ml = np.prod(ref.header.get_zooms()[:3]) / 1000
    assert visit["review"]["volumes_ml"]["ET"] == pytest.approx(10 * vox_ml, rel=1e-3)
    assert len(visit["review_history"]) == 1  # earlier approval kept

    # sign-off needs a reviewer name; deletion needs a reason
    assert client.post(f"/api/patients/{pid}/visits/{vid}/review",
                       data={"reviewer": " ", "decision": "approved"}).status_code == 400
    r = client.delete(f"/api/patients/{pid}/visits/{vid}", params={"reviewer": "Dr Test",
                                                                   "reason": "duplicate"})
    assert r.json()["visits"][0]["deleted"]["reason"] == "duplicate"


def test_rejects_misaligned_inputs(client, synthetic, tmp_path):
    pid = client.post("/api/patients", json={"label": "Bad"}).json()["id"]
    d = synthetic / "PatientID_0001" / "Timepoint_1"
    bad = tmp_path / "small.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((10, 10, 10), np.float32), np.eye(4)), str(bad))
    files = {s: (f"{s}.nii.gz", open(next(d.glob(f"*_{s}.nii.gz")), "rb"), "application/gzip")
             for s in ("t1", "t1c", "t2")}
    files["flair"] = ("flair.nii.gz", open(bad, "rb"), "application/gzip")
    vid = client.post(f"/api/patients/{pid}/visits", data={"day": "1"}, files=files).json()["id"]
    for _ in range(60):
        v = client.get(f"/api/patients/{pid}").json()["visits"][0]
        if v["status"] != "processing":
            break
        time.sleep(0.25)
    assert v["status"] == "failed" and "same grid" in v["error"]
