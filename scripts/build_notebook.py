"""Generate training/BMRI_train_colab.ipynb (run: python scripts/build_notebook.py)."""
import nbformat as nbf
from pathlib import Path

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = [
md("""# BMRI v2: train the segmentation model (free Colab)

This notebook trains BMRI's 3D U-Net on the prepared MU-Glioma-Post cache, evaluates it on held-out patients, and exports the model for the app.

**Before you start**
1. `Runtime → Change runtime type → T4 GPU`.
2. Upload `BMRI_cache.zip` (from `scripts/prepare_dataset.py`) and `bmri_code.zip` to Google Drive in `MyDrive/BMRI/`.

**Free Colab disconnects.** That's fine: everything is checkpointed to Drive every epoch. After a disconnect, run all cells again (`Runtime → Run all`) and training resumes where it stopped.

**Don't run the test evaluation until training is finished.** The test patients are held out to give an honest final score."""),
md("## 1. Connect Google Drive and get the code"),
code("""from google.colab import drive
drive.mount('/content/drive')

DRIVE_DIR = '/content/drive/MyDrive/BMRI'
CACHE_ZIP = f'{DRIVE_DIR}/BMRI_cache.zip'
CODE_ZIP  = f'{DRIVE_DIR}/bmri_code.zip'   # backend + training code (until the repo is on GitHub)
REPO_URL  = ''                             # optional: your public GitHub repo URL instead of CODE_ZIP
RUN_DIR   = f'{DRIVE_DIR}/runs/v2_main'    # checkpoints, logs and results live here

import os, subprocess, zipfile, shutil
if REPO_URL:
    if not os.path.exists('/content/bmri'):
        subprocess.run(['git', 'clone', '-q', REPO_URL, '/content/bmri'], check=True)
    else:
        subprocess.run(['git', '-C', '/content/bmri', 'pull', '-q'], check=True)
else:
    shutil.rmtree('/content/bmri', ignore_errors=True)   # always use the latest code zip
    with zipfile.ZipFile(CODE_ZIP) as z:
        z.extractall('/content')
print(sorted(os.listdir('/content/bmri')))
!pip -q install nibabel"""),
md("## 2. Copy the data to the Colab disk (much faster than reading from Drive)"),
code("""import zipfile, glob
CACHE_DIR = '/content/cache'
if not os.path.exists(f'{CACHE_DIR}/index.csv'):
    with zipfile.ZipFile(CACHE_ZIP) as z:
        z.extractall('/content')
    # the zip may contain a top-level folder; find index.csv wherever it landed
    idx = glob.glob('/content/**/index.csv', recursive=True)
    idx = [p for p in idx if '/drive/' not in p and '/content/bmri/' not in p]
    CACHE_DIR = os.path.dirname(idx[0])
print('cache:', CACHE_DIR, len(glob.glob(f'{CACHE_DIR}/*.npz')), 'timepoints')

import torch
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE - switch the runtime to T4 GPU')"""),
md("## 3. Configure the run"),
code("""import sys
sys.path.insert(0, '/content/bmri/training')
sys.path.insert(0, '/content/bmri/backend')
from bmri_train import TrainConfig, train, evaluate, export_model, load_index, make_splits
from bmri.model import DEFAULT_CONFIG

cfg = TrainConfig(
    cache_dir=CACHE_DIR,
    run_dir=RUN_DIR,
    epochs=120,            # ~200 patches per epoch
    iters_per_epoch=200,
    batch_size=2,
    val_every=5,
    max_minutes=170,       # stop cleanly before free Colab's time limit
    model=dict(DEFAULT_CONFIG),
)
df = load_index(CACHE_DIR)
splits = make_splits(cfg, df)
df['split'] = df.patient.map(splits)
print(df.groupby('split').agg(patients=('patient','nunique'), timepoints=('file','count')))"""),
md("## 4. Train (re-run this cell after a disconnect to continue)"),
code("""best = train(cfg)
print('best checkpoint:', best)"""),
md("## 5. Training curves"),
code("""import pandas as pd, matplotlib.pyplot as plt
h = pd.read_csv(f'{RUN_DIR}/history.csv')
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(h.epoch, h.loss); ax[0].set_title('training loss'); ax[0].set_xlabel('epoch')
v = h.dropna(subset=['val_mean'])
for k in ['val_WT', 'val_TC', 'val_ET', 'val_RC']:
    ax[1].plot(v.epoch, v[k], marker='o', label=k[4:])
ax[1].set_ylim(0, 1); ax[1].legend(); ax[1].set_title('validation Dice'); ax[1].set_xlabel('epoch')
plt.show()"""),
md("""## 6. Final evaluation on the held-out test patients

Run this **once**, after training is finished. It reports per-region Dice with patient-level bootstrap 95% confidence intervals, volume agreement (Bland-Altman), boundary distance (HD95), and the error in volume *change* between consecutive scans, the measurement BMRI is built for."""),
code("""summary = evaluate(cfg, 'test', tta=True)
import json
rows = []
for reg, e in summary['regions'].items():
    rows.append({'region': reg,
                 'Dice (patient mean)': round(e['dice_patient_mean'], 3),
                 '95% CI': f"{e['dice_ci95'][0]:.3f}-{e['dice_ci95'][1]:.3f}",
                 'cases scored': e['n_cases_scored'],
                 'volume bias (mL)': round(e['volume_bias_ml'], 2),
                 'change error (mL)': round(e.get('change_abs_err_ml_patient_mean', float('nan')), 2)})
display(pd.DataFrame(rows))
print(f"{summary['n_patients']} test patients, {summary['n_timepoints']} scans, {summary['n_intervals']} scan-to-scan intervals")
from IPython.display import Image
Image(f'{RUN_DIR}/eval_test_plots.png')"""),
md("## 7. Export the model for the app\nDownload `bmri_model.pt` and put it in `backend/models/` on your Mac."),
code("""out = export_model(cfg)
print(out)
from google.colab import files
files.download(str(out))"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"accelerator": "GPU", "colab": {"provenance": []},
                                                "kernelspec": {"name": "python3", "display_name": "Python 3"}})
Path(__file__).resolve().parent.parent.joinpath("training", "BMRI_train_colab.ipynb").write_text(nbf.writes(nb))
print("wrote training/BMRI_train_colab.ipynb")
