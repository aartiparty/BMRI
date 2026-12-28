"""Training and evaluation, run from training/BMRI_train_colab.ipynb.

A few decisions that matter for trusting the numbers:
- The split is by patient, not by scan. Most patients have several scans, and
  splitting scans would let the model see a test patient's earlier MRI.
- Checkpoints are picked on validation only. The test set is scored once.
- Everything checkpoints every epoch because free Colab disconnects.
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from bmri.labels import NUM_CLASSES, all_region_keys, region_mask  # noqa: E402
from bmri.model import DEFAULT_CONFIG, build_network, sliding_window_logits  # noqa: E402

EVAL_REGIONS = ["WT", "TC", "ET", "RC", "NETC", "SNFH"]


@dataclass
class TrainConfig:
    cache_dir: str
    run_dir: str
    seed: int = 42
    split_fractions: tuple[float, float, float] = (0.7, 0.1, 0.2)  # train, val, test
    epochs: int = 120
    iters_per_epoch: int = 200
    batch_size: int = 2
    lr: float = 3e-4
    weight_decay: float = 1e-5
    fg_prob: float = 0.67          # fraction of patches centred on a lesion voxel
    val_every: int = 5
    max_minutes: float = 170.0     # stop cleanly before a free-Colab session ends
    num_workers: int = 2
    amp: bool = True
    model: dict = field(default_factory=lambda: dict(DEFAULT_CONFIG))

    def save(self) -> None:
        Path(self.run_dir).mkdir(parents=True, exist_ok=True)
        (Path(self.run_dir) / "config.json").write_text(json.dumps(asdict(self), indent=2))



def tp_number(tp: str) -> int:
    m = re.search(r"(\d+)", str(tp))
    return int(m.group(1)) if m else 0


def load_index(cache_dir: str) -> pd.DataFrame:
    df = pd.read_csv(Path(cache_dir) / "index.csv")
    df["tp_num"] = df["timepoint"].map(tp_number)
    return df


def make_splits(cfg: TrainConfig, df: pd.DataFrame) -> dict[str, str]:
    # Saved on first run and never regenerated, so a resumed run can't reshuffle
    # patients between splits.
    path = Path(cfg.run_dir) / "splits.json"
    if path.exists():
        return json.loads(path.read_text())
    patients = sorted(df["patient"].unique())
    rng = random.Random(cfg.seed)
    rng.shuffle(patients)
    n = len(patients)
    n_tr = int(round(cfg.split_fractions[0] * n))
    n_va = max(1, int(round(cfg.split_fractions[1] * n)))
    splits = {p: "train" for p in patients[:n_tr]}
    splits.update({p: "val" for p in patients[n_tr:n_tr + n_va]})
    splits.update({p: "test" for p in patients[n_tr + n_va:]})
    Path(cfg.run_dir).mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=2))
    return splits


def load_cases(cache_dir: str, files: list[str]) -> list[dict]:
    cases = []
    for f in files:
        z = np.load(Path(cache_dir) / f)
        cases.append({"file": f, "image": z["image"], "label": z["label"]})
    return cases


class PatchDataset(torch.utils.data.IterableDataset):
    # Most of the brain is background, so 2/3 of patches are centred on a lesion
    # voxel, with the label chosen at random so tiny classes like NETC get seen.

    def __init__(self, cases: list[dict], roi: list[int], fg_prob: float, seed: int):
        self.cases, self.roi, self.fg_prob, self.seed = cases, roi, fg_prob, seed
        # sampling from a capped list of voxel coords is much faster than np.argwhere every step
        self.fg = []
        for c in cases:
            per = {}
            for v in range(1, NUM_CLASSES):
                idx = np.argwhere(c["label"] == v)
                if len(idx):
                    per[v] = idx[np.random.default_rng(0).permutation(len(idx))[:4000]]
            self.fg.append(per)

    def _crop(self, img, lab, center):
        roi = self.roi
        shape = lab.shape
        start = [int(np.clip(c - r // 2, 0, max(s - r, 0))) for c, r, s in zip(center, roi, shape)]
        sl = tuple(slice(s, s + r) for s, r in zip(start, roi))
        im, lb = img[(slice(None),) + sl], lab[sl]
        pad = [(0, max(r - s, 0)) for r, s in zip(roi, lb.shape)]
        if any(p[1] for p in pad):
            im = np.pad(im, [(0, 0)] + pad)
            lb = np.pad(lb, pad)
        return im, lb

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (info.id if info else 0) + int(time.time()))
        while True:
            i = rng.integers(len(self.cases))
            c, fg = self.cases[i], self.fg[i]
            lab = c["label"]
            if fg and rng.random() < self.fg_prob:
                v = rng.choice(list(fg))  # class-balanced choice of lesion label
                center = fg[v][rng.integers(len(fg[v]))]
            else:
                center = [rng.integers(s) for s in lab.shape]
            im, lb = self._crop(c["image"], lab, center)
            im = im.astype(np.float32)
            for ax in range(3):  # random flips
                if rng.random() < 0.5:
                    im, lb = np.flip(im, ax + 1), np.flip(lb, ax)
            scale = rng.uniform(0.9, 1.1, size=(im.shape[0], 1, 1, 1))
            shift = rng.uniform(-0.1, 0.1, size=(im.shape[0], 1, 1, 1))
            im = (im * scale + shift * (im != 0)).astype(np.float32)
            yield torch.from_numpy(np.ascontiguousarray(im)), torch.from_numpy(np.ascontiguousarray(lb)).long()



def dice_ce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # CE alone under-weights the small regions; Dice alone is unstable early on.
    ce = F.cross_entropy(logits, target)
    probs = torch.softmax(logits.float(), dim=1)
    onehot = F.one_hot(target, NUM_CLASSES).permute(0, 4, 1, 2, 3).float()
    dims = (0, 2, 3, 4)
    inter = (probs * onehot).sum(dims)
    denom = probs.sum(dims) + onehot.sum(dims)
    dice = (2 * inter + 1e-5) / (denom + 1e-5)
    return ce + (1 - dice[1:].mean())


def dice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    # NaN (not 1.0) when the region is absent from both, so "correctly found
    # nothing" doesn't inflate the averages. Those cases are counted separately.
    ps, gs = pred.sum(), gt.sum()
    if ps == 0 and gs == 0:
        return float("nan")
    return float(2 * (pred & gt).sum() / (ps + gs))


def hd95(pred: np.ndarray, gt: np.ndarray, spacing) -> float:
    """Boundary distance in mm (95th percentile, so one stray voxel doesn't dominate)."""
    if not pred.any() or not gt.any():
        return float("nan")
    ps = pred ^ ndimage.binary_erosion(pred)
    gs = gt ^ ndimage.binary_erosion(gt)
    dt_g = ndimage.distance_transform_edt(~gs, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~ps, sampling=spacing)
    d = np.concatenate([dt_g[ps], dt_p[gs]])
    return float(np.percentile(d, 95))


def bootstrap_ci(values_by_patient: dict[str, list[float]], n_boot: int = 2000,
                 seed: int = 0) -> tuple[float, float, float]:
    # Resample patients, not scans: scans from the same person aren't independent,
    # and treating them as if they were would make the CIs too narrow.
    pm = np.array([np.nanmean(v) for v in values_by_patient.values()
                   if np.isfinite(np.nanmean(v)) if len(v)])
    if len(pm) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    boots = [rng.choice(pm, len(pm), replace=True).mean() for _ in range(n_boot)]
    return float(pm.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))



def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_case(net, image: np.ndarray, roi, device, tta: bool = False) -> np.ndarray:
    x = torch.from_numpy(image.astype(np.float32)[None]).to(device)
    flips = [()] + ([(2,), (3,), (4,)] if tta else [])
    acc = 0
    for f in flips:
        xi = torch.flip(x, f) if f else x
        p = torch.softmax(sliding_window_logits(net, xi, roi), 1)
        acc = acc + (torch.flip(p, f) if f else p)
    probs = (acc / len(flips))[0]
    lab = probs.argmax(0).cpu().numpy().astype(np.uint8)
    lab[np.all(image == 0, axis=0)] = 0
    return lab


def validate(net, cases, roi, device) -> dict[str, float]:
    net.eval()
    scores = {k: [] for k in ["WT", "TC", "ET", "RC"]}
    for c in cases:
        pred = predict_case(net, c["image"], roi, device)
        for k in scores:
            scores[k].append(dice_score(region_mask(pred, k), region_mask(c["label"], k)))
    net.train()
    out = {k: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
           for k, v in scores.items()}
    out["mean"] = float(np.nanmean([out[k] for k in ["WT", "TC", "ET", "RC"]]))
    return out


def train(cfg: TrainConfig, log=print) -> Path:
    t_start = time.time()
    run = Path(cfg.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    cfg.save()
    torch.manual_seed(cfg.seed)
    df = load_index(cfg.cache_dir)
    splits = make_splits(cfg, df)
    df["split"] = df["patient"].map(splits)
    log(f"Patients: {pd.Series(splits).value_counts().to_dict()}  "
        f"Timepoints: {df['split'].value_counts().to_dict()}")
    train_cases = load_cases(cfg.cache_dir, df[df.split == "train"]["file"].tolist())
    val_cases = load_cases(cfg.cache_dir, df[df.split == "val"]["file"].tolist())

    device = _device()
    net = build_network(cfg.model).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = cfg.epochs * cfg.iters_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start_epoch, best, history = 0, -1.0, []
    last = run / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        net.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        log(f"Resumed from epoch {start_epoch} (best val mean Dice {best:.3f})")

    ds = PatchDataset(train_cases, cfg.model["roi_size"], cfg.fg_prob, cfg.seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size,
                                         num_workers=cfg.num_workers,
                                         persistent_workers=cfg.num_workers > 0)
    it = iter(loader)
    net.train()
    for epoch in range(start_epoch, cfg.epochs):
        t0, losses = time.time(), []
        for _ in range(cfg.iters_per_epoch):
            x, y = next(it)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = dice_ce_loss(net(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 12.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        rec = {"epoch": epoch, "loss": float(np.mean(losses)), "minutes": (time.time() - t0) / 60}
        if (epoch + 1) % cfg.val_every == 0 or epoch == cfg.epochs - 1:
            v = validate(net, val_cases, cfg.model["roi_size"], device)
            rec.update({f"val_{k}": val for k, val in v.items()})
            if v["mean"] > best:
                best = v["mean"]
                torch.save({"state_dict": net.state_dict(), "config": cfg.model,
                            "epoch": epoch, "val": v}, run / "best.pt")
        history.append(rec)
        torch.save({"state_dict": net.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best": best, "history": history,
                    "config": cfg.model}, last)
        pd.DataFrame(history).to_csv(run / "history.csv", index=False)
        log(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
        if (time.time() - t_start) / 60 > cfg.max_minutes:
            log(f"Time budget reached after epoch {epoch}. Re-run train() to continue.")
            break
    return run / "best.pt"



def evaluate(cfg: TrainConfig, split: str = "test", checkpoint: str = "best.pt",
             tta: bool = True, log=print) -> dict:
    # Note: scored on the 1.5 mm model grid, not the original 1 mm images, so
    # volumes here can differ slightly from the app's (which measures at 1 mm).
    run = Path(cfg.run_dir)
    df = load_index(cfg.cache_dir)
    splits = make_splits(cfg, df)
    df["split"] = df["patient"].map(splits)
    sub = df[df.split == split].sort_values(["patient", "tp_num"])
    device = _device()
    ck = torch.load(run / checkpoint, map_location=device, weights_only=False)
    net = build_network(ck["config"]).to(device).eval()
    net.load_state_dict(ck["state_dict"])
    spacing = cfg.model["spacing_mm"]
    vml = float(np.prod(spacing)) / 1000
    rows = []
    for k, r in enumerate(sub.itertuples(), 1):
        z = np.load(Path(cfg.cache_dir) / r.file)
        img, gt = z["image"], z["label"]
        t0 = time.time()
        pred = predict_case(net, img, ck["config"]["roi_size"], device, tta=tta)
        row = {"patient": r.patient, "timepoint": r.timepoint, "tp_num": r.tp_num,
               "seconds": round(time.time() - t0, 2)}
        for reg in EVAL_REGIONS:
            pm, gm = region_mask(pred, reg), region_mask(gt, reg)
            row[f"dice_{reg}"] = dice_score(pm, gm)
            row[f"hd95_{reg}"] = hd95(pm, gm, spacing) if reg in ("WT", "TC", "ET") else float("nan")
            row[f"vol_pred_{reg}"] = float(pm.sum()) * vml
            row[f"vol_gt_{reg}"] = float(gm.sum()) * vml
            row[f"present_gt_{reg}"] = bool(gm.any())
            row[f"present_pred_{reg}"] = bool(pm.any())
        rows.append(row)
        if k % 10 == 0 or k == len(sub):
            log(f"  evaluated {k}/{len(sub)}")
    per_case = pd.DataFrame(rows)
    per_case.to_csv(run / f"eval_{split}_per_case.csv", index=False)

    # The measurement BMRI exists for: how well the predicted change between two
    # consecutive scans matches the change in the expert outlines.
    long_rows = []
    for pid, g in per_case.groupby("patient"):
        g = g.sort_values("tp_num")
        for a, b in zip(g.iloc[:-1].itertuples(), g.iloc[1:].itertuples()):
            rec = {"patient": pid, "from": a.timepoint, "to": b.timepoint}
            for reg in ["WT", "TC", "ET", "RC"]:
                d_pred = getattr(b, f"vol_pred_{reg}") - getattr(a, f"vol_pred_{reg}")
                d_gt = getattr(b, f"vol_gt_{reg}") - getattr(a, f"vol_gt_{reg}")
                rec[f"change_pred_{reg}"] = d_pred
                rec[f"change_gt_{reg}"] = d_gt
                rec[f"change_abs_err_{reg}"] = abs(d_pred - d_gt)
                rec[f"same_direction_{reg}"] = bool(np.sign(d_pred) == np.sign(d_gt))
            long_rows.append(rec)
    longitudinal = pd.DataFrame(long_rows)
    longitudinal.to_csv(run / f"eval_{split}_longitudinal.csv", index=False)

    summary = {"split": split, "checkpoint": checkpoint, "tta": tta,
               "n_patients": int(per_case.patient.nunique()), "n_timepoints": len(per_case),
               "n_intervals": len(longitudinal), "spacing_mm": spacing, "regions": {}}
    for reg in EVAL_REGIONS:
        by_p = per_case.groupby("patient")[f"dice_{reg}"].apply(list).to_dict()
        mean, lo, hi = bootstrap_ci(by_p)
        d = per_case[f"dice_{reg}"]
        err = per_case[f"vol_pred_{reg}"] - per_case[f"vol_gt_{reg}"]
        fp = int(((~per_case[f"present_gt_{reg}"]) & per_case[f"present_pred_{reg}"]).sum())
        fn = int((per_case[f"present_gt_{reg}"] & ~per_case[f"present_pred_{reg}"]).sum())
        entry = {"dice_patient_mean": mean, "dice_ci95": [lo, hi],
                 "dice_median_case": float(np.nanmedian(d)) if d.notna().any() else None,
                 "n_cases_scored": int(d.notna().sum()),
                 "n_cases_absent_in_both": int(d.isna().sum()),
                 "false_positive_cases": fp, "missed_cases": fn,
                 "volume_bias_ml": float(err.mean()),
                 "volume_limits_of_agreement_ml": [float(err.mean() - 1.96 * err.std()),
                                                   float(err.mean() + 1.96 * err.std())]}
        if reg in ("WT", "TC", "ET"):
            hd = per_case.groupby("patient")[f"hd95_{reg}"].apply(list).to_dict()
            entry["hd95_mm_patient_mean"] = bootstrap_ci(hd)[0]
        if reg in ("WT", "TC", "ET", "RC") and len(longitudinal):
            ch = longitudinal.groupby("patient")[f"change_abs_err_{reg}"].apply(list).to_dict()
            m, l, h = bootstrap_ci(ch)
            entry["change_abs_err_ml_patient_mean"] = m
            entry["change_abs_err_ci95"] = [l, h]
            entry["change_same_direction_pct"] = float(100 * longitudinal[f"same_direction_{reg}"].mean())
        summary["regions"][reg] = entry
    (run / f"eval_{split}_summary.json").write_text(json.dumps(summary, indent=2))
    _plots(per_case, longitudinal, run, split)
    log(json.dumps({r: {k: (round(v, 3) if isinstance(v, float) else v)
                        for k, v in e.items() if k in ("dice_patient_mean", "dice_ci95",
                                                        "change_abs_err_ml_patient_mean")}
                    for r, e in summary["regions"].items()}, indent=1))
    return summary


def _plots(per_case: pd.DataFrame, longitudinal: pd.DataFrame, run: Path, split: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    regs = ["WT", "TC", "ET", "RC"]
    data = [per_case[f"dice_{r}"].dropna().values for r in regs]
    axes[0].boxplot(data, tick_labels=regs, showmeans=True)
    axes[0].set_title("Dice per case")
    axes[0].set_ylim(0, 1)
    gt, pr = per_case["vol_gt_WT"], per_case["vol_pred_WT"]
    mean, diff = (gt + pr) / 2, pr - gt
    axes[1].scatter(mean, diff, s=12, alpha=0.6)
    for y, ls in [(diff.mean(), "-"), (diff.mean() + 1.96 * diff.std(), "--"),
                  (diff.mean() - 1.96 * diff.std(), "--")]:
        axes[1].axhline(y, ls=ls, color="gray")
    axes[1].set_title("Bland-Altman: whole-lesion volume")
    axes[1].set_xlabel("Mean of AI and reference (mL)")
    axes[1].set_ylabel("AI minus reference (mL)")
    if len(longitudinal):
        axes[2].scatter(longitudinal["change_gt_WT"], longitudinal["change_pred_WT"], s=12, alpha=0.6)
        lim = np.nanmax(np.abs(longitudinal[["change_gt_WT", "change_pred_WT"]].values)) * 1.05
        axes[2].plot([-lim, lim], [-lim, lim], color="gray", ls="--")
        axes[2].set_xlim(-lim, lim)
        axes[2].set_ylim(-lim, lim)
    axes[2].set_title("Change between visits: whole lesion")
    axes[2].set_xlabel("Reference change (mL)")
    axes[2].set_ylabel("AI change (mL)")
    fig.tight_layout()
    fig.savefig(run / f"eval_{split}_plots.png", dpi=150)
    plt.close(fig)


def export_model(cfg: TrainConfig, checkpoint: str = "best.pt",
                 out_name: str = "bmri_model.pt", version: str | None = None) -> Path:
    # Weights + config only (no optimizer state), so the file is small enough to share.
    run = Path(cfg.run_dir)
    ck = torch.load(run / checkpoint, map_location="cpu", weights_only=False)
    config = dict(ck["config"])
    config["version"] = version or time.strftime("v2-%Y%m%d")
    config["trained_on"] = "MU-Glioma-Post (patient-level split, see splits.json)"
    config["val"] = ck.get("val")
    out = run / out_name
    torch.save({"state_dict": ck["state_dict"], "config": config}, out)
    return out
