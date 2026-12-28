"""3D U-Net used for both training and inference.

Written in plain PyTorch. v1 used MONAI, but the current MONAI release doesn't
import on recent PyTorch, and training on Colab shouldn't depend on whichever
version happens to be installed that day.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .labels import NUM_CLASSES, SEQUENCES

DEFAULT_CONFIG: dict = {
    "architecture": "ResUNet3D",
    "in_channels": len(SEQUENCES),
    "out_channels": NUM_CLASSES,
    "channels": [16, 32, 64, 128, 256],
    "dropout": 0.1,
    "spacing_mm": [1.5, 1.5, 1.5],
    "roi_size": [96, 96, 96],
    "sequences": list(SEQUENCES),
    "name": "BMRI ResUNet3D",
    "version": "untrained",
}


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(cout, affine=True)
        self.conv2 = nn.Conv3d(cout, cout, 3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(cout, affine=True)
        self.drop = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        self.skip = (nn.Identity() if cin == cout and stride == 1 else
                     nn.Sequential(nn.Conv3d(cin, cout, 1, stride=stride, bias=False),
                                   nn.InstanceNorm3d(cout, affine=True)))

    def forward(self, x):
        y = F.leaky_relu(self.norm1(self.conv1(x)), 0.01)
        y = self.drop(y)
        y = self.norm2(self.conv2(y))
        return F.leaky_relu(y + self.skip(x), 0.01)


class ResUNet3D(nn.Module):
    # Instance norm rather than batch norm: with batch size 2 on a free Colab GPU,
    # batch statistics are too noisy to be useful.

    def __init__(self, in_channels: int, out_channels: int, channels: list[int],
                 dropout: float = 0.0):
        super().__init__()
        self.stem = ResBlock(in_channels, channels[0])
        self.down = nn.ModuleList(
            ResBlock(channels[i], channels[i + 1], stride=2, dropout=dropout)
            for i in range(len(channels) - 1))
        self.up = nn.ModuleList(
            nn.ConvTranspose3d(channels[i + 1], channels[i], 2, stride=2)
            for i in reversed(range(len(channels) - 1)))
        self.dec = nn.ModuleList(
            ResBlock(channels[i] * 2, channels[i])
            for i in reversed(range(len(channels) - 1)))
        self.head = nn.Conv3d(channels[0], out_channels, 1)

    def forward(self, x):
        skips = [self.stem(x)]
        for d in self.down:
            skips.append(d(skips[-1]))
        y = skips.pop()
        for up, dec in zip(self.up, self.dec):
            y = up(y)
            s = skips.pop()
            if y.shape[2:] != s.shape[2:]:  # odd input sizes leave the upsampled map 1 voxel short
                y = F.interpolate(y, size=s.shape[2:], mode="trilinear", align_corners=False)
            y = dec(torch.cat([y, s], dim=1))
        return self.head(y)


def build_network(config: dict) -> nn.Module:
    if config.get("architecture") != "ResUNet3D":
        raise ValueError(f"Unsupported architecture {config.get('architecture')}")
    return ResUNet3D(config["in_channels"], config["out_channels"],
                     config["channels"], config.get("dropout", 0.0))


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        return torch.device("mps")
    return torch.device("cpu")


def _gaussian_weight(roi: list[int], sigma_scale: float = 0.125) -> torch.Tensor:
    # Predictions near a window's edge have less context, so they count for less
    # when overlapping windows are blended.
    axes = []
    for n in roi:
        c = (n - 1) / 2.0
        s = n * sigma_scale
        axes.append(torch.exp(-((torch.arange(n) - c) ** 2) / (2 * s * s)))
    w = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    return (w / w.max()).clamp_min(1e-3)


@torch.no_grad()
def sliding_window_logits(net: nn.Module, x: torch.Tensor, roi: list[int],
                          overlap: float = 0.5, n_classes: int = NUM_CLASSES) -> torch.Tensor:
    """x is (1, C, X, Y, Z); returns blended logits of the same spatial size."""
    _, _, *shape = x.shape
    pad = [max(r - s, 0) for r, s in zip(roi, shape)]
    if any(pad):
        x = F.pad(x, [0, pad[2], 0, pad[1], 0, pad[0]])
    _, _, *pshape = x.shape
    steps = []
    for r, s in zip(roi, pshape):
        stride = max(int(r * (1 - overlap)), 1)
        n = max(math.ceil((s - r) / stride), 0) + 1
        steps.append(sorted({min(i * stride, s - r) for i in range(n)}))
    weight = _gaussian_weight(roi).to(x.device)
    out = torch.zeros((1, n_classes, *pshape), device=x.device)
    norm = torch.zeros((1, 1, *pshape), device=x.device)
    for i in steps[0]:
        for j in steps[1]:
            for k in steps[2]:
                sl = (slice(None), slice(None), slice(i, i + roi[0]),
                      slice(j, j + roi[1]), slice(k, k + roi[2]))
                logits = net(x[sl]).float()
                out[sl] += logits * weight
                norm[sl] += weight
    out = out / norm
    return out[:, :, :shape[0], :shape[1], :shape[2]]


@dataclass
class Segmenter:
    network: nn.Module
    config: dict
    device: torch.device = field(default_factory=pick_device)

    @classmethod
    def from_checkpoint(cls, path: str) -> "Segmenter":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        config = {**DEFAULT_CONFIG, **ckpt.get("config", {})}
        net = build_network(config)
        net.load_state_dict(ckpt["state_dict"])
        seg = cls(network=net, config=config)
        seg.network.to(seg.device).eval()
        return seg

    @torch.no_grad()
    def predict_proba(self, image: np.ndarray, tta: bool = True) -> np.ndarray:
        # Flip TTA does double duty: averaging the 4 passes is a bit more accurate,
        # and their disagreement is what the uncertainty map shows.
        x = torch.from_numpy(np.ascontiguousarray(image[None])).to(self.device)
        flips: list[tuple[int, ...]] = [()] + ([(2,), (3,), (4,)] if tta else [])
        acc = None
        for f in flips:
            xi = torch.flip(x, f) if f else x
            logits = sliding_window_logits(self.network, xi, self.config["roi_size"],
                                           n_classes=self.config["out_channels"])
            p = torch.softmax(logits, dim=1)
            p = torch.flip(p, f) if f else p
            acc = p if acc is None else acc + p
        return (acc / len(flips))[0].cpu().numpy()


def normalized_entropy(probs: np.ndarray) -> np.ndarray:
    """Entropy of the averaged prediction, scaled so 1 = completely unsure."""
    p = np.clip(probs, 1e-8, 1.0)
    ent = -(p * np.log(p)).sum(axis=0)
    return (ent / np.log(probs.shape[0])).astype(np.float32)
