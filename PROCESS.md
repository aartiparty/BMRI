# Build log

A dated record of how BMRI v2 was built: what was tried, what broke, and what was decided.

## Background

BMRI v1 was a first prototype: a pretrained nnU-Net and two MONAI BasicUNets inside a review app, written up in a draft manuscript. Reviewing that draft exposed problems v1 could not answer: there were no per-patient results or confidence intervals, and the pretrained model may already have seen the cases it was tested on. The v1 code was also not at hand. v2 is a rebuild from scratch designed around those gaps.

## Log

### 2026-12-24
- Decided to rebuild from scratch rather than patch v1.
- Chose MU-Glioma-Post (TCIA) as the training data: public, post-treatment, longitudinal, with neuroradiologist-refined outlines in the same four-label scheme as BraTS 2024.
- Set up the repository (backend, frontend, training, scripts).
- Homebrew's node@20 had been disabled upstream; installed current Node instead.
- Dropped MONAI in favour of a plain-PyTorch 3D U-Net, because the current MONAI release does not import on recent PyTorch and Colab's preinstalled version can change at any time.

### 2026-12-25 to 12-26
- Downloaded the 11 GB dataset. Aspera would not start from Safari at first and needed troubleshooting.
- First dry run of the data preparation found **0 usable scans out of 596**. MU names FLAIR `t2f` and plain T1 `t1n`, so the matcher counted FLAIR as a second T2. Fixed the filename rules; the next dry run found 594 complete timepoints from 203 patients (2 lacked outlines).
- Checked the labels before training: all four regions are present across the dataset (cavity in 520 of 594 scans, non-enhancing core in only 315, median 1.1 mL).
- Built a compact training cache (1.5 mm, cropped, float16): 11 GB down to 1.8 GB, small enough for Google Drive.
- Split by patient (142 train / 20 validation / 41 test) so no person appears in both training and testing.
- Trained on a free Colab T4: 120 epochs, about 0.84 minutes each, in one session. Validation Dice levelled off around epoch 40–60.
- Scored the held-out test set once: whole lesion Dice 0.85 (95% CI 0.81–0.89), enhancing tissue 0.65, cavity 0.55, non-enhancing core 0.32. Direction of whole-lesion change correct in 77 of 79 scan-to-scan intervals.

### 2026-12-27
- Linked test results to the clinical spreadsheet. In the 8 IDH1-mutant test patients, whole-lesion Dice held up (0.84 vs 0.86) but enhancing-tissue Dice fell to 0.25 (vs 0.77). Enhancing tissue is a median 1% of the lesion in these tumors versus 17% in wildtype, so small errors dominate. Exploratory, but it points to validating separately by molecular group.
- Built the demo from four test-set patients (0097, 0065, 0079, 0034), including 0034 as an honest failure case. Added a comparison with the expert outline and real scan days and treatment events from the clinical data.
- Rewrote the interface text and code comments for readability, and replaced overlapping treatment labels on the timeline with numbered markers and a key.

## Next
- Remove small disconnected false positives (the cause of the worst boundary errors), judged on validation data only.
- Validate on independent clinical data, with a focus on IDH-mutant glioma and on how long clinicians' corrections take.
- Add a standard brain atlas so the region table appears for real patients.
