"""Nucleus detector for nuclear IHC markers (Ki-67, later ER / PR).

    python -m ml train-nuclei --config ml/configs/train_nuclei.toml

Point annotations (the centre of each tumour nucleus, positive or negative)
are turned into one Gaussian heat map per class. A U-Net on a ResNet encoder
predicts these maps; nuclei are the local maxima of the strongest map, their
class the map that is strongest there. This keeps the result checkable: every
counted nucleus has a position that the viewer can draw.

Metrics, on whole held-out images:
  * detection: a prediction matches an unmatched annotation of the same class
    within ``match_radius_um``; precision, recall and F1 per class and their mean;
  * the marker index per image (positive / all nuclei), as a pathologist reports
    it: mean absolute error and correlation against the annotated index.

``strong_augment`` simulates other labs in training: stain amounts and vectors,
haematoxylin over DAB, white point, contrast, blur and nucleus size. BCData
comes from one lab, and without it the positive / negative output does not
carry over to other staining. With it, epoch and threshold are chosen on the
mean over the validation images as they are and with a fixed simulated shift.

The detection threshold is chosen on validation after training and stored in
the checkpoint together with everything inference needs.

Run directory ``<runs_dir>/<run_name>/``: best.pt, last.pt, config.json,
history.json, metrics.json, images_<split>.csv (counts and index per image),
train.log.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
import tomllib
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models

from app.config import REPO_ROOT
from ml.model import IMAGENET_MEAN, IMAGENET_STD, Normalize, resolve_device
from ml.stains import STAINS, UNMIX
from ml.train import Logger, gpu_augment, seed_everything, stain_augment

CHECKPOINT_FORMAT = "ihc-nuclei-1"
ENCODERS = ("resnet18", "resnet34", "resnet50")


# ---------------------------------------------------------------------------
# Config


@dataclass
class NucleiConfig:
    # Output of `ml prepare-bcdata` (manifest.csv, points.csv, images/, config.json).
    data_dir: Path
    encoder: str = "resnet34"
    pretrained: bool = True
    epochs: int = 60
    batch_size: int = 16
    crop: int = 256
    lr: float = 3e-4
    weight_decay: float = 1e-4
    # Gaussian sigma of the target peaks, in micrometres.
    sigma_um: float = 1.5
    # Two detections closer than this are one nucleus.
    min_distance_um: float = 3.0
    # A detection matches an annotation of its class within this distance.
    match_radius_um: float = 5.0
    augment: bool = True
    stain_augment: float = 0.05
    # Simulate other labs (see `lab_shift`) and change nucleus size by up to this factor.
    strong_augment: bool = False
    scale_jitter: float = 1.0
    early_stopping: int = 10
    seed: int = 42
    device: str = "cuda"
    amp: bool = True
    num_workers: int = 8
    runs_dir: Path = REPO_ROOT / "runs"
    run_name: str | None = None

    @classmethod
    def load(cls, path: Path, **overrides) -> NucleiConfig:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        flat: dict = {}
        for section in ("data", "model", "train", "output"):
            flat.update(raw.get(section, {}))
        flat.update({k: v for k, v in overrides.items() if v is not None})
        unknown = set(flat) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown options: {', '.join(sorted(unknown))}")
        for key in ("data_dir", "runs_dir"):
            if key in flat:
                p = Path(flat[key])
                flat[key] = p if p.is_absolute() else REPO_ROOT / p
        config = cls(**flat)
        if config.encoder not in ENCODERS:
            raise ValueError(f"encoder must be one of {ENCODERS}")
        if config.crop % 32:
            raise ValueError("crop must be a multiple of 32")
        return config

    def as_dict(self) -> dict:
        d = asdict(self)
        d["data_dir"], d["runs_dir"] = str(self.data_dir), str(self.runs_dir)
        return d


# ---------------------------------------------------------------------------
# Model


class _Up(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class NucleiNet(nn.Module):
    """U-Net with a torchvision ResNet encoder; output: one logit map per class at input size."""

    def __init__(self, encoder: str = "resnet34", n_classes: int = 2, pretrained: bool = True) -> None:
        super().__init__()
        if encoder not in ENCODERS:
            raise ValueError(f"encoder must be one of {ENCODERS}")
        net = getattr(models, encoder)(weights="DEFAULT" if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)  # /2
        self.pool = net.maxpool  # /4
        self.layers = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])  # /4 /8 /16 /32
        ch = [64, 64, 128, 256, 512] if encoder != "resnet50" else [64, 256, 512, 1024, 2048]
        self.up4 = _Up(ch[4], ch[3], 256)
        self.up3 = _Up(256, ch[2], 128)
        self.up2 = _Up(128, ch[1], 64)
        self.up1 = _Up(64, ch[0], 32)
        self.up0 = _Up(32, 0, 32)
        self.head = nn.Conv2d(32, n_classes, 1)
        # Peaks are rare: start from a low prior so early training is stable (CenterNet).
        nn.init.constant_(self.head.bias, -2.19)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        f1 = self.layers[0](self.pool(s0))
        f2 = self.layers[1](f1)
        f3 = self.layers[2](f2)
        f4 = self.layers[3](f3)
        y = self.up4(f4, f3)
        y = self.up3(y, f2)
        y = self.up2(y, f1)
        y = self.up1(y, s0)
        y = self.up0(y, None)
        return self.head(y)


def save_checkpoint(path: Path, model: nn.Module, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"format": CHECKPOINT_FORMAT, "state_dict": state, **meta}, path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> tuple[NucleiNet, dict[str, Any]]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    if data.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a nucleus checkpoint ({CHECKPOINT_FORMAT})")
    model = NucleiNet(data["encoder"], len(data["classes"]), pretrained=False)
    model.load_state_dict(data["state_dict"])
    model.to(device).eval()
    return model, {k: v for k, v in data.items() if k != "state_dict"}


# ---------------------------------------------------------------------------
# Targets, peaks, matching


def heatmaps(points: np.ndarray, labels: np.ndarray, shape: tuple[int, int], n_classes: int, sigma: float) -> np.ndarray:
    """(n_classes, h, w) float32 maps: max of Gaussians at the points, exactly 1 at each rounded centre."""
    h, w = shape
    out = np.zeros((n_classes, h, w), dtype=np.float32)
    r = max(1, int(math.ceil(3 * sigma)))
    for (x, y), c in zip(points, labels):
        cx, cy = int(round(x)), int(round(y))
        if not (0 <= cx < w and 0 <= cy < h):
            continue
        x0, x1, y0, y1 = max(0, cx - r), min(w, cx + r + 1), max(0, cy - r), min(h, cy + r + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2)).astype(np.float32)
        np.maximum(out[c, y0:y1, x0:x1], g, out=out[c, y0:y1, x0:x1])
    return out


def focal_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    """Penalty-reduced focal loss of CenterNet (Zhou et al., 2019), normalised by the number of peaks."""
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = target.ge(0.999).float()
    neg = 1.0 - pos
    pos_loss = torch.log(p) * (1 - p) ** alpha * pos
    neg_loss = torch.log(1 - p) * p**alpha * (1 - target) ** beta * neg
    n = pos.sum().clamp(min=1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / n


def find_peaks(prob: torch.Tensor, threshold: float, min_distance: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per image of a (n, c, h, w) probability batch: (xy points, class, score) of local maxima.

    One nucleus is either positive or negative, so peaks are found on the
    strongest class at each pixel and take that class.
    """
    score, cls = prob.max(dim=1)
    k = 2 * max(1, min_distance) + 1
    local = F.max_pool2d(score[:, None], k, stride=1, padding=k // 2)[:, 0]
    keep = (score == local) & (score > threshold)
    out = []
    for i in range(prob.shape[0]):
        ys, xs = torch.nonzero(keep[i], as_tuple=True)
        out.append((
            torch.stack([xs, ys], dim=1).cpu().numpy().astype(np.float64),
            cls[i, ys, xs].cpu().numpy(),
            score[i, ys, xs].float().cpu().numpy(),
        ))
    return out


def match(pred: np.ndarray, truth: np.ndarray, radius: float) -> int:
    """Greedy one-to-one matching by distance; number of pairs closer than `radius`."""
    if len(pred) == 0 or len(truth) == 0:
        return 0
    d = np.linalg.norm(pred[:, None, :] - truth[None, :, :], axis=-1)
    pairs = np.argwhere(d <= radius)
    order = np.argsort(d[pairs[:, 0], pairs[:, 1]], kind="stable")
    used_p, used_t, n = set(), set(), 0
    for i in order:
        a, b = pairs[i]
        if a in used_p or b in used_t:
            continue
        used_p.add(a)
        used_t.add(b)
        n += 1
    return n


def score_images(images: list[dict], classes: list[str], radius: float) -> dict:
    """Detection metrics per class and marker-index agreement over images with pred/true points."""
    tp = defaultdict(int)
    n_pred = defaultdict(int)
    n_true = defaultdict(int)
    index_true, index_pred = [], []
    for im in images:
        for c in range(len(classes)):
            p = im["pred_xy"][im["pred_cls"] == c]
            t = im["true_xy"][im["true_cls"] == c]
            tp[c] += match(p, t, radius)
            n_pred[c] += len(p)
            n_true[c] += len(t)
        pos = len(classes) - 1  # the last class is the positive one
        nt, npd = len(im["true_cls"]), len(im["pred_cls"])
        if nt:
            index_true.append(float((im["true_cls"] == pos).sum() / nt))
            index_pred.append(float((im["pred_cls"] == pos).sum() / npd) if npd else 0.0)
    per_class = {}
    for c, name in enumerate(classes):
        precision = tp[c] / n_pred[c] if n_pred[c] else 0.0
        recall = tp[c] / n_true[c] if n_true[c] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1,
                           "predicted": n_pred[c], "annotated": n_true[c]}
    it, ip = np.array(index_true), np.array(index_pred)
    return {
        "per_class": per_class,
        "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])),
        "index_mae": float(np.abs(it - ip).mean()) if len(it) else None,
        "index_corr": float(np.corrcoef(it, ip)[0, 1]) if len(it) > 1 and it.std() and ip.std() else None,
        "images": len(images),
    }


# ---------------------------------------------------------------------------
# Data


def read_dataset(data_dir: Path) -> tuple[list[dict], dict]:
    manifest = data_dir / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} not found; run `python -m ml prepare-bcdata` first")
    with manifest.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    points: dict[str, list] = defaultdict(list)
    with (data_dir / "points.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            points[r["image"]].append((float(r["x"]), float(r["y"]), int(r["label"])))
    for r in rows:
        p = np.array(points.get(r["path"], []), dtype=np.float64).reshape(-1, 3)
        r["xy"], r["cls"] = p[:, :2], p[:, 2].astype(np.int64)
    config = json.loads((data_dir / "config.json").read_text(encoding="utf-8"))
    return rows, config


class NucleiDataset(Dataset):
    """Training: random crop + flips/rotations with targets. Evaluation: whole image padded to /32."""

    def __init__(self, rows: list[dict], root: Path, n_classes: int, sigma: float, crop: int | None, augment: bool,
                 scale_jitter: float = 1.0):
        self.rows, self.root, self.n_classes, self.sigma = rows, root, n_classes, sigma
        self.crop, self.augment, self.scale_jitter = crop, augment, scale_jitter

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        with Image.open(self.root / row["path"]) as image:
            image = image.convert("RGB")
            scale = 1.0
            if self.crop and self.augment and self.scale_jitter > 1:
                scale = self.scale_jitter ** random.uniform(-1, 1)
                image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.BICUBIC)
            img = np.asarray(image)
        xy, cls = row["xy"] * scale, row["cls"]
        h, w = img.shape[:2]
        if self.crop:
            # Pad small images, then cut a random window.
            ph, pw = max(0, self.crop - h), max(0, self.crop - w)
            if ph or pw:
                img = np.pad(img, ((0, ph), (0, pw), (0, 0)), constant_values=255)
                h, w = img.shape[:2]
            y0, x0 = random.randint(0, h - self.crop), random.randint(0, w - self.crop)
            img = img[y0 : y0 + self.crop, x0 : x0 + self.crop]
            xy = xy - [x0, y0]
            inside = (xy[:, 0] >= -0.5) & (xy[:, 1] >= -0.5) & (xy[:, 0] < self.crop - 0.5) & (xy[:, 1] < self.crop - 0.5)
            xy, cls = xy[inside], cls[inside]
            h = w = self.crop
            if self.augment:
                if random.random() < 0.5:
                    img, xy = img[:, ::-1], np.c_[w - 1 - xy[:, 0], xy[:, 1]]
                if random.random() < 0.5:
                    img, xy = img[::-1], np.c_[xy[:, 0], h - 1 - xy[:, 1]]
                if random.random() < 0.5:  # transpose = rotation by 90 combined with the flips above
                    img, xy = img.transpose(1, 0, 2), xy[:, ::-1]
        else:
            ph, pw = (-h) % 32, (-w) % 32
            img = np.pad(img, ((0, ph), (0, pw), (0, 0)), constant_values=255)
        target = heatmaps(xy, cls, img.shape[:2], self.n_classes, self.sigma)
        tensor = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)
        return tensor, torch.from_numpy(target), index


def lab_shift(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Float 0..255 RGB batch as if stained and scanned elsewhere; every image gets its own shift.

    In optical density: haematoxylin and DAB amounts, extra haematoxylin where
    there is DAB (nuclei that turn blue-black), slightly turned stain vectors.
    Then the white point, contrast and blur of the camera or scanner.
    """
    n, dev = x.shape[0], x.device

    def u(low: float, high: float, *shape: int) -> torch.Tensor:
        return low + (high - low) * torch.rand((n, *shape), device=dev, generator=generator)

    od = -torch.log10(x.clamp(1, 255) / 255)
    unmix = torch.as_tensor(UNMIX, dtype=torch.float32, device=dev)
    stains = torch.as_tensor(STAINS, dtype=torch.float32, device=dev)
    amounts = torch.einsum("nchw,cs->nshw", od, unmix)
    h, d, rest = amounts.unbind(1)
    masked = (u(0, 1) < 0.4).float() * u(0.2, 0.9)  # share of the images where DAB goes blue-black
    d_new = d * (1.4 / 0.35) ** u(0, 1, 1, 1) * 0.35
    h_new = torch.where(h > 0, h * 2.0 ** u(-1, 1, 1, 1), h) + masked[:, None, None] * d.clamp(0, 1.5)
    turned = stains[None] + 0.05 * (2 * u(0, 1, 3, 3) - 1)
    turned = turned / turned.norm(dim=2, keepdim=True)
    od = torch.einsum("nshw,nsc->nchw", torch.stack([h_new, d_new, rest], 1), turned)
    od = od.clamp_min(0) * u(0.8, 1.2, 1, 1, 1)
    white = 255 * u(0.75, 1.25, 1, 1, 1) * u(0.95, 1.05, 3, 1, 1)
    out = (white * 10**-od).clamp(0, 255)

    sigma = u(0.01, 1.6) * (u(0, 1) < 0.6).float() + 0.01
    t = torch.arange(-4, 5, device=dev, dtype=torch.float32)
    k = torch.exp(-(t[None] ** 2) / (2 * sigma[:, None] ** 2))
    k = (k / k.sum(1, keepdim=True)).repeat_interleave(3, 0)
    y = F.pad(out, (4, 4, 4, 4), mode="replicate").flatten(0, 1)[None]
    y = F.conv2d(y, k[:, None, None, :], groups=3 * n)
    return F.conv2d(y, k[:, None, :, None], groups=3 * n).view_as(out)


# ---------------------------------------------------------------------------
# Training and evaluation


@torch.no_grad()
def predict_maps(model, normalize, loader, device, amp, shift: bool = False) -> tuple[dict[int, np.ndarray], float]:
    """Probability maps per dataset index and the mean loss; `shift` applies the same `lab_shift` on every call."""
    model.eval()
    generator = torch.Generator(device).manual_seed(0)
    maps, loss_sum, n = {}, 0.0, 0
    for images, targets, index in loader:
        images, targets = images.to(device), targets.to(device)
        if shift:
            images = lab_shift(images.float(), generator)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits = model(normalize(images))
        loss_sum += focal_loss(logits, targets).item() * len(images)
        n += len(images)
        prob = torch.sigmoid(logits.float())
        for p, i in zip(prob, index.tolist()):
            maps[i] = p.half().cpu()
    return maps, loss_sum / max(n, 1)


def detect_from_maps(rows: list[dict], maps: dict, threshold: float, min_distance: int) -> list[dict]:
    images = []
    for i, row in enumerate(rows):
        h, w = int(row["height"]), int(row["width"])
        prob = maps[i][:, :h, :w].float()[None]
        xy, cls, score = find_peaks(prob, threshold, min_distance)[0]
        images.append({"path": row["path"], "pred_xy": xy, "pred_cls": cls, "score": score,
                       "true_xy": row["xy"], "true_cls": row["cls"]})
    return images


def choose_threshold(rows, maps, classes, min_distance, radius) -> tuple[float, dict]:
    best = (0.3, None)
    for t in np.round(np.arange(0.1, 0.71, 0.05), 2):
        m = score_images(detect_from_maps(rows, maps, float(t), min_distance), classes, radius)
        if best[1] is None or m["macro_f1"] > best[1]["macro_f1"]:
            best = (float(t), m)
    return best


def _loader(rows, root, n_classes, sigma, crop, augment, config, shuffle) -> DataLoader:
    ds = NucleiDataset(rows, root, n_classes, sigma, crop, augment, config.scale_jitter)
    return DataLoader(ds, batch_size=config.batch_size if crop else 1, shuffle=shuffle,
                      num_workers=config.num_workers, pin_memory=True, drop_last=shuffle and len(rows) > config.batch_size,
                      persistent_workers=config.num_workers > 0 and shuffle)


def train(config: NucleiConfig) -> Path:
    seed_everything(config.seed)
    device = resolve_device(config.device)
    rows, dataset_config = read_dataset(config.data_dir)
    classes = list(dataset_config["classes"])
    mpp = float(dataset_config["target_mpp"])
    sigma, min_distance = config.sigma_um / mpp, max(1, round(config.min_distance_um / mpp))
    radius = config.match_radius_um / mpp
    splits = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    if not splits["train"] or not splits["val"]:
        raise ValueError("need train and val images")

    version = config.run_name or f"nuclei-{dataset_config.get('marker', 'ihc')}-{datetime.now():%Y%m%d-%H%M%S}"
    run_dir = config.runs_dir / version
    run_dir.mkdir(parents=True, exist_ok=False)
    log = Logger(run_dir / "train.log")
    (run_dir / "config.json").write_text(json.dumps({"train": config.as_dict(), "dataset": dataset_config}, indent=2),
                                         encoding="utf-8")
    log(f"Run {version} on {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    for s, part in splits.items():
        log(f"  {s:<5} {len(part):>5} images  " + "  ".join(
            f"{c}:{sum(int((r['cls'] == k).sum()) for r in part)}" for k, c in enumerate(classes)))
    log(f"  {mpp} um/px: sigma {sigma:.1f} px, min distance {min_distance} px, match radius {radius:.1f} px")

    train_loader = _loader(splits["train"], config.data_dir, len(classes), sigma, config.crop, config.augment, config, True)
    val_loader = _loader(splits["val"], config.data_dir, len(classes), sigma, None, False, config, False)
    model = NucleiNet(config.encoder, len(classes), config.pretrained).to(device)
    normalize = Normalize().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    total_steps = config.epochs * max(1, len(train_loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=config.lr, total_steps=total_steps, pct_start=0.05)
    use_amp = config.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    meta_base = {"model_version": version, "task": "nuclei", "marker": dataset_config.get("marker"),
                 "encoder": config.encoder, "classes": classes, "target_mpp": mpp,
                 "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
                 "min_distance_px": min_distance, "match_radius_px": radius, "threshold": 0.3}

    history, best, stale = [], -1.0, 0
    for epoch in range(config.epochs):
        model.train()
        started, loss_sum, n = time.time(), 0.0, 0
        for images, targets, _ in train_loader:
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            x = images.float()
            if config.strong_augment:
                shifted = torch.rand(len(x), device=device) < 0.8  # some images stay as they are
                if shifted.any():
                    x[shifted] = lab_shift(x[shifted])
            if config.augment:
                x = gpu_augment(stain_augment(x, config.stain_augment))
            with torch.autocast(device.type, enabled=use_amp):
                logits = model(normalize(x))
            loss = focal_loss(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * len(images)
            n += len(images)
        maps, val_loss = predict_maps(model, normalize, val_loader, device, config.amp)
        val = score_images(detect_from_maps(splits["val"], maps, 0.3, min_distance), classes, radius)
        selected = val["macro_f1"]
        if config.strong_augment:
            shifted_maps, _ = predict_maps(model, normalize, val_loader, device, config.amp, shift=True)
            f1_shifted = score_images(detect_from_maps(splits["val"], shifted_maps, 0.3, min_distance), classes,
                                      radius)["macro_f1"]
            selected = (selected + f1_shifted) / 2
        improved = selected > best
        record = {"epoch": epoch + 1, "train_loss": loss_sum / max(n, 1), "val_loss": val_loss,
                  "val_macro_f1": val["macro_f1"], "val_index_mae": val["index_mae"],
                  "seconds": round(time.time() - started, 1)}
        if config.strong_augment:
            record["val_macro_f1_shifted"] = f1_shifted
        history.append(record)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        log(f"epoch {epoch + 1:>3}/{config.epochs}  train loss {record['train_loss']:.4f}  val loss {val_loss:.4f}  "
            f"f1 {val['macro_f1']:.3f} (" + " ".join(f"{c} {v['f1']:.3f}" for c, v in val["per_class"].items())
            + f")  index MAE {val['index_mae']:.3f}"
            + (f"  shifted f1 {f1_shifted:.3f}" if config.strong_augment else "") + f"  {record['seconds']}s" + ("  *" if improved else ""))
        save_checkpoint(run_dir / "last.pt", model, {**meta_base, "epoch": epoch + 1})
        if improved:
            best, stale = selected, 0
            save_checkpoint(run_dir / "best.pt", model, {**meta_base, "epoch": epoch + 1})
        else:
            stale += 1
            if config.early_stopping and stale >= config.early_stopping:
                log(f"Early stopping: no improvement in {config.early_stopping} epochs")
                break

    model, meta = load_checkpoint(run_dir / "best.pt", device)
    maps, _ = predict_maps(model, normalize, val_loader, device, config.amp)
    tuning_rows, tuning_maps = splits["val"], maps
    if config.strong_augment:
        shifted_maps, _ = predict_maps(model, normalize, val_loader, device, config.amp, shift=True)
        tuning_rows = splits["val"] * 2
        tuning_maps = {**maps, **{i + len(splits["val"]): m for i, m in shifted_maps.items()}}
    threshold, val_metrics = choose_threshold(tuning_rows, tuning_maps, classes, min_distance, radius)
    meta["threshold"] = threshold
    save_checkpoint(run_dir / "best.pt", model, meta)
    log(f"Best epoch {meta['epoch']}; threshold {threshold} chosen on val (macro F1 {val_metrics['macro_f1']:.3f})")
    results = {"val": val_metrics, "threshold": threshold, "best_epoch": meta["epoch"]}
    for split in ("val", "test"):
        if not splits[split]:
            continue
        loader = val_loader if split == "val" else _loader(splits[split], config.data_dir, len(classes), sigma, None,
                                                          False, config, False)
        maps, _ = predict_maps(model, normalize, loader, device, config.amp)
        images = detect_from_maps(splits[split], maps, threshold, min_distance)
        m = score_images(images, classes, radius)
        results[split] = m
        write_images_csv(run_dir / f"images_{split}.csv", images, classes)
        log(f"{split}: macro F1 {m['macro_f1']:.3f}  "
            + "  ".join(f"{c}: P {v['precision']:.3f} R {v['recall']:.3f} F1 {v['f1']:.3f}" for c, v in m["per_class"].items())
            + f"  index MAE {m['index_mae']:.3f}" + (f" r {m['index_corr']:.3f}" if m["index_corr"] is not None else ""))
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    log.close()
    print(f"\nRun saved to {run_dir}")
    return run_dir


def write_images_csv(path: Path, images: list[dict], classes: list[str]) -> None:
    pos = len(classes) - 1
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "true_positive", "true_negative", "pred_positive", "pred_negative", "true_index", "pred_index"])
        for im in images:
            tp, tn = int((im["true_cls"] == pos).sum()), int((im["true_cls"] != pos).sum())
            pp, pn = int((im["pred_cls"] == pos).sum()), int((im["pred_cls"] != pos).sum())
            writer.writerow([im["path"], tp, tn, pp, pn,
                             round(tp / (tp + tn), 4) if tp + tn else "", round(pp / (pp + pn), 4) if pp + pn else ""])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, dest="batch_size")
    parser.add_argument("--device")
    parser.add_argument("--run-name", dest="run_name")
    args = parser.parse_args(argv)
    config = NucleiConfig.load(args.config, epochs=args.epochs, batch_size=args.batch_size, device=args.device,
                               run_name=args.run_name)
    train(config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
