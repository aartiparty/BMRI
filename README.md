# BMRI: tracking treated brain tumors on MRI, with a clinician in the loop

BMRI segments post-treatment glioma MRI into four regions, shows where the model is unsure, lets a reviewer correct and sign off each scan, and builds a volume timeline for each patient.

> Research prototype. Not a medical device. Outlined regions are MRI abnormalities, not proof of living tumor.

**What it does**

- **Segmentation:** a 3D residual U-Net (pure PyTorch) labels enhancing tissue (ET), non-enhancing tumor core (NETC), surrounding FLAIR hyperintensity (SNFH) and resection cavity (RC) from T1, T1 with contrast, T2 and FLAIR.
- **Uncertainty map:** test-time augmentation (four flipped predictions) gives a voxelwise entropy map that shows reviewers where to look.
- **Review and sign-off:** reviewers edit the outlines in the browser and sign off with their name. The unedited AI mask is always kept.
- **Longitudinal timeline:** volumes per region across scans, with treatment events and CSV export.
- **Brain-region map:** overlap of the lesion with an atlas parcellation (MU-Glioma-Post images are registered to the SRI24 atlas).
- **Learn mode:** what each MRI sequence and region means biologically, and where the measurements stop being trustworthy.

## Repository layout

```
backend/    FastAPI server + the bmri Python package (model, preprocessing, measurements)
frontend/   React + NiiVue web app (demo mode with static data, or live with the backend)
training/   bmri_train.py (training/evaluation) and BMRI_train_colab.ipynb
scripts/    dataset preparation, synthetic test data, notebook builder
PROCESS.md  dated log of how the project was built
```

## Quick start (macOS, Apple Silicon)

```bash
brew install python@3.11 node@20

# backend
cd backend
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                       # runs the test suite on a synthetic phantom
uvicorn bmri.api:app --reload --port 8000

# frontend (new terminal)
cd frontend
npm install
npm run dev                               # demo mode (static data in public/demo)
VITE_API_URL=http://localhost:8000 npm run dev   # live mode, talks to the backend
```

Open http://localhost:5173.

## Training the model

1. Download **MU-Glioma-Post** from The Cancer Imaging Archive (CC BY 4.0, about 11 GB).
2. Build the compact training cache on your Mac (about 2–3 GB):
   ```bash
   python scripts/prepare_dataset.py --raw ~/Downloads/MU-Glioma-Post --out ~/BMRI_cache --dry-run
   python scripts/prepare_dataset.py --raw ~/Downloads/MU-Glioma-Post --out ~/BMRI_cache
   cd ~ && zip -r BMRI_cache.zip BMRI_cache
   ```
3. Upload `BMRI_cache.zip` to Google Drive (`MyDrive/BMRI/`), open `training/BMRI_train_colab.ipynb` in Colab on a T4 GPU, and run all cells. Training checkpoints to Drive every epoch and resumes after a disconnect.
4. Download `bmri_model.pt` into `backend/models/`.

**Evaluation design:** patients are split 70/10/20 into train, validation and test, and all scans of a person stay in one split. Checkpoints are chosen on validation only, and the test split is evaluated once. Reported metrics: Dice per region with patient-level bootstrap 95% CIs, HD95, volume bias with limits of agreement, and the absolute error in volume change between consecutive scans.

## Brain-region atlas (optional)

Put a parcellation in SRI24 space at `backend/atlas/atlas.nii.gz`, with a CSV of `id,name` rows at `backend/atlas/atlas_labels.csv`. The server finds them on startup. Without an atlas, the region table is hidden.

## Building the demo from real test patients

```bash
python scripts/build_demo.py \
    --raw "/path/to/MU-Glioma-Post" \
    --clinical "/path/to/MU-Glioma-Post_ClinicalData-July2025.xlsx" \
    --splits results/v2/splits.json \
    --patients PatientID_0097 PatientID_0065 PatientID_0079 PatientID_0034
cd frontend && npm run build              # static site in frontend/dist
```

The script segments every scan with the trained model, stores the dataset's expert outline for comparison, and takes scan days and treatment events from the clinical spreadsheet. It refuses patients outside the test split, so the demo only shows people the model never trained on.

## Data and credits

- MU-Glioma-Post: University of Missouri Post-operative Glioma Dataset, The Cancer Imaging Archive, CC BY 4.0, DOI 10.7937/7K9K-3C83.
- Label scheme: BraTS 2024 post-treatment adult glioma challenge.
- Viewer: [NiiVue](https://github.com/niivue/niivue).

## Limitations

- No independent clinical validation yet. Results come from held-out patients of a single public dataset.
- Inputs must be skull-stripped and co-registered. Raw clinical DICOM import isn't implemented.
- Volumes and region overlap don't distinguish tumor from treatment effect.
- Atlas overlap is approximate: tumors distort anatomy, and atlases describe an average brain.

## Author

Aarti Raju
