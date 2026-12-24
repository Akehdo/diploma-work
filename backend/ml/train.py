"""Train the HER2 patch classifier on the output of ``ml prepare``.

    python -m ml train --config ml/configs/train_her2.toml

Every patch is trained with its slide's HER2 score (weak labels). The slide
score is the argmax of the mean patch probabilities. After each epoch the
model is evaluated on the validation split; the best epoch (by
``select_metric``) is saved and finally evaluated on validation and test.

The classes and the task name come from the dataset's config.json, so the
same script trains the tumour / non-tumour model on the output of
``ml prepare-annotations``. Its manifest has a ``group`` column (the
annotated region); "slide" metrics are then computed per region.

Run directory ``<runs_dir>/<model_version>/``:

    best.pt / last.pt           checkpoints (ml.model.load_checkpoint)
    config.json                 training config + the dataset config it used
    history.json                per-epoch loss and validation metrics
    metrics.json                patch- and slide-level metrics of best.pt on val and test
    predictions_<split>.csv     per-patch probabilities
    slides_<split>.csv          per-slide mean probabilities and predicted score
    train.log                   the console output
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
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from app.config import REPO_ROOT
from ml.her2match import SCORES
from ml.metrics import format_confusion, summarize
from ml.model import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    Normalize,
    build_model,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
)

SELECT_METRICS = (
    "patch_macro_f1",
    "patch_qwk",
    "patch_accuracy",
    "slide_macro_f1",
    "slide_qwk",
    "slide_accuracy",
    "loss",
)


@dataclass
class TrainConfig:
    # Output directory of `ml prepare` (manifest.csv, patches/, config.json).
    patches_dir: Path
    backbone: str = "resnet50"
    pretrained: bool = True
    epochs: int = 20
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 1
    # "sampler": oversample rare scores so batches are balanced;
    # "loss": inverse-frequency class weights; "none".
    balance: str = "sampler"
    # Patches drawn per training epoch; 0 = size of the training split.
    samples_per_epoch: int = 0
    augment: bool = True
    # Stain jitter in HED space (scale and shift of each stain), e.g. 0.05; 0 disables.
    # Only applied when augment is on.
    stain_augment: float = 0.0
    # Optional HER2 checkpoint (best.pt of an earlier run) to start from instead of
    # ImageNet weights: fine-tuning on another dataset. Backbone and classes must match.
    init_checkpoint: Path | None = None
    # Model selection on the validation split; "loss" is minimised, others maximised.
    select_metric: str = "patch_macro_f1"
    # Stop after this many epochs without improvement; 0 disables.
    early_stopping: int = 5
    seed: int = 42
    # "cuda" (fails without a GPU), "cpu" or "auto".
    device: str = "cuda"
    amp: bool = True
    num_workers: int = 8
    runs_dir: Path = REPO_ROOT / "runs"
    # Optional fixed name of the run directory; default her2-<backbone>-<timestamp>.
    run_name: str | None = None

    @classmethod
    def load(cls, path: Path, **overrides) -> TrainConfig:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        flat: dict = {}
        for section in ("data", "model", "train", "output"):
            flat.update(raw.get(section, {}))
        flat.update({k: v for k, v in overrides.items() if v is not None})
        known = {f.name for f in fields(cls)}
        unknown = set(flat) - known
        if unknown:
            raise ValueError(f"Unknown training options: {', '.join(sorted(unknown))}")
        for key in ("patches_dir", "runs_dir", "init_checkpoint"):
            if key in flat:
                p = Path(flat[key])
                flat[key] = p if p.is_absolute() else REPO_ROOT / p
        config = cls(**flat)
        config.validate()
        return config

    def validate(self) -> None:
        if self.balance not in ("sampler", "loss", "none"):
            raise ValueError("balance must be 'sampler', 'loss' or 'none'")
        if self.select_metric not in SELECT_METRICS:
            raise ValueError(f"select_metric must be one of {SELECT_METRICS}")
        if self.epochs <= 0 or self.batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
        if not 0 <= self.stain_augment < 1:
            raise ValueError("stain_augment must be in [0, 1)")

    def as_dict(self) -> dict:
        d = asdict(self)
        d["patches_dir"] = str(self.patches_dir)
        d["runs_dir"] = str(self.runs_dir)
        d["init_checkpoint"] = str(self.init_checkpoint) if self.init_checkpoint else None
        return d


# ---------------------------------------------------------------------------
# Data


def read_manifest(patches_dir: Path) -> list[dict]:
    path = patches_dir / "manifest.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python -m ml prepare` first")
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["label"] = int(r["label"])
        # Empty when the source does not say which slide a patch is from.
        r["slide_id"] = int(r["slide_id"]) if r["slide_id"] else None
    return rows


class PatchDataset(Dataset):
    """Patches as uint8 CHW tensors; geometric augmentation only.

    Colour is left alone on purpose: DAB intensity is what separates HER2
    scores, so hue/saturation jitter would blur the labels. Mild brightness
    and contrast changes are applied on the GPU (see `gpu_augment`).
    """

    def __init__(self, rows: list[dict], root: Path, augment: bool) -> None:
        self.rows = rows
        self.root = root
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        with Image.open(self.root / row["path"]) as image:
            array = np.asarray(image.convert("RGB"))
        tensor = torch.from_numpy(array.copy()).permute(2, 0, 1)
        if self.augment:
            if random.random() < 0.5:
                tensor = tensor.flip(2)
            if random.random() < 0.5:
                tensor = tensor.flip(1)
            tensor = torch.rot90(tensor, random.randint(0, 3), dims=(1, 2))
        return tensor.contiguous(), row["label"], index


def gpu_augment(x: torch.Tensor) -> torch.Tensor:
    """Per-sample brightness (+-10 %) and contrast (+-10 %) on a float 0-255 batch."""
    n = x.shape[0]
    brightness = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.9, 1.1)
    contrast = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.9, 1.1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - mean) * contrast + mean * brightness).clamp(0, 255)


# Ruifrok & Johnston stain vectors (rows: hematoxylin, eosin, DAB), as in skimage.color.
_RGB_FROM_HED = torch.tensor(
    [[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]], dtype=torch.float32
)
_RGB_FROM_HED = _RGB_FROM_HED / _RGB_FROM_HED.norm(dim=1, keepdim=True)
_HED_FROM_RGB = torch.linalg.inv(_RGB_FROM_HED)


def stain_augment(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Per-sample HED jitter on a float 0-255 NCHW batch (Tellez et al., 2018).

    Each stain concentration c becomes c * U(1-sigma, 1+sigma) + U(-sigma, sigma),
    so the model sees other strengths of hematoxylin and DAB than in its training lab.
    """
    if sigma <= 0:
        return x
    n = x.shape[0]
    m = _HED_FROM_RGB.to(x.device)
    od = -torch.log((x.clamp(0, 255) + 1.0) / 256.0)          # N,3,H,W optical density
    hed = torch.einsum("nchw,cd->ndhw", od, m)
    scale = torch.empty(n, 3, 1, 1, device=x.device).uniform_(1 - sigma, 1 + sigma)
    shift = torch.empty(n, 3, 1, 1, device=x.device).uniform_(-sigma, sigma)
    hed = hed * scale + shift
    od = torch.einsum("ndhw,dc->nchw", hed, _RGB_FROM_HED.to(x.device))
    return (256.0 * torch.exp(-od) - 1.0).clamp(0, 255)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_loader(
    rows: list[dict],
    root: Path,
    config: TrainConfig,
    train: bool,
    device: torch.device,
) -> DataLoader:
    dataset = PatchDataset(rows, root, augment=train and config.augment)
    generator = torch.Generator().manual_seed(config.seed + (0 if train else 1))
    sampler = None
    shuffle = False
    if train:
        if config.balance == "sampler":
            counts = Counter(r["label"] for r in rows)
            weights = [1.0 / counts[r["label"]] for r in rows]
            sampler = WeightedRandomSampler(
                weights, config.samples_per_epoch or len(rows), replacement=True, generator=generator
            )
        elif config.samples_per_epoch:
            sampler = WeightedRandomSampler(
                [1.0] * len(rows),
                config.samples_per_epoch,
                replacement=config.samples_per_epoch > len(rows),
                generator=generator,
            )
        else:
            shuffle = True
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=config.num_workers > 0,
        worker_init_fn=_worker_init,
        generator=generator,
        drop_last=False,
    )


# ---------------------------------------------------------------------------
# Evaluation


@torch.no_grad()
def predict(
    model: nn.Module,
    normalize: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool,
    n_classes: int = len(SCORES),
) -> tuple[np.ndarray, float]:
    """Softmax probabilities in dataset order and the mean cross-entropy."""
    model.eval()
    probs = np.zeros((len(loader.dataset), n_classes), dtype=np.float32)
    loss_sum, count = 0.0, 0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    for images, labels, index in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits = model(normalize(images))
        logits = logits.float()
        loss_sum += criterion(logits, labels).item()
        count += labels.numel()
        probs[index.numpy()] = torch.softmax(logits, dim=1).cpu().numpy()
    return probs, loss_sum / max(count, 1)


def has_slides(rows: list[dict]) -> bool:
    return all(r.get("group") or r["slide_id"] is not None for r in rows)


def slide_level(rows: list[dict], probs: np.ndarray) -> list[dict]:
    """Mean patch probability per slide (or per ``group``) -> predicted label."""
    by_slide: dict[int | str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_slide[r.get("group") or r["slide_id"]].append(i)
    result = []
    for slide_id in sorted(by_slide, key=str):
        idx = by_slide[slide_id]
        mean = probs[idx].mean(axis=0)
        result.append(
            {
                "slide_id": slide_id,
                "label": rows[idx[0]]["label"],
                "pred": int(mean.argmax()),
                "patches": len(idx),
                "probs": mean,
            }
        )
    return result


def evaluate_split(
    rows: list[dict], probs: np.ndarray, loss: float | None = None, classes: tuple[str, ...] = SCORES
) -> dict:
    """Patch metrics, and slide metrics (None when patches have no slide ids)."""
    patch_pred = probs.argmax(axis=1)
    out = {"patch": summarize([r["label"] for r in rows], patch_pred, classes), "slide": None}
    if has_slides(rows):
        slides = slide_level(rows, probs)
        out["slide"] = summarize([s["label"] for s in slides], [s["pred"] for s in slides], classes)
    if loss is not None:
        out["loss"] = loss
    return out


def metric_value(metrics: dict, name: str) -> float:
    if name == "loss":
        return -metrics["loss"]
    level, key = name.split("_", 1)
    if metrics[level] is None:
        raise ValueError(f"select_metric {name!r} needs slide ids, which this dataset does not have")
    return metrics[level][key]


def write_predictions(
    run_dir: Path, split: str, rows: list[dict], probs: np.ndarray, classes: tuple[str, ...] = SCORES
) -> None:
    with (run_dir / f"predictions_{split}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "slide_id", "label", "pred", *[f"p_{s}" for s in classes]])
        for r, p in zip(rows, probs):
            writer.writerow([r["path"], r["slide_id"], r["label"], int(p.argmax()), *np.round(p, 5)])
    if not has_slides(rows):
        return
    with (run_dir / f"slides_{split}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["slide_id", "score", "pred_score", "patches", *[f"p_{s}" for s in classes]])
        for s in slide_level(rows, probs):
            writer.writerow(
                [s["slide_id"], classes[s["label"]], classes[s["pred"]], s["patches"], *np.round(s["probs"], 5)]
            )


# ---------------------------------------------------------------------------
# Training


class Logger:
    def __init__(self, path: Path) -> None:
        self.file = path.open("a", encoding="utf-8")

    def __call__(self, message: str) -> None:
        print(message, flush=True)
        self.file.write(message + "\n")
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def lr_factor(epoch: int, step: int, steps_per_epoch: int, config: TrainConfig) -> float:
    """Linear warm-up, then cosine decay to 1 % of the base learning rate."""
    progress = epoch + step / max(steps_per_epoch, 1)
    if progress < config.warmup_epochs:
        return max(progress / config.warmup_epochs, 0.01)
    span = max(config.epochs - config.warmup_epochs, 1e-9)
    t = min((progress - config.warmup_epochs) / span, 1.0)
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))


def train(config: TrainConfig) -> Path:
    seed_everything(config.seed)
    device = resolve_device(config.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    rows = read_manifest(config.patches_dir)
    splits = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    if not splits["train"] or not splits["val"]:
        raise ValueError("manifest needs patches in both train and val splits")
    dataset_config_path = config.patches_dir / "config.json"
    dataset_config = (
        json.loads(dataset_config_path.read_text(encoding="utf-8")) if dataset_config_path.exists() else {}
    )

    if config.select_metric.startswith("slide_") and not has_slides(splits["val"]):
        raise ValueError(f"select_metric {config.select_metric!r} needs slide ids, which this dataset does not have")

    classes = tuple(dataset_config.get("classes", SCORES))
    task = dataset_config.get("task", "her2")
    version = config.run_name or f"{task}-{config.backbone}-{datetime.now():%Y%m%d-%H%M%S}"
    run_dir = config.runs_dir / version
    run_dir.mkdir(parents=True, exist_ok=False)
    log = Logger(run_dir / "train.log")
    (run_dir / "config.json").write_text(
        json.dumps({"train": config.as_dict(), "dataset": dataset_config}, indent=2), encoding="utf-8"
    )

    log(f"Run {version} on {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    for s, part in splits.items():
        per_score = Counter(classes[r["label"]] for r in part)
        slides = len({r["slide_id"] for r in part}) if has_slides(part) else "?"
        log(f"  {s:<5} {slides:>3} slides {len(part):>7} patches  " + " ".join(f"{k}:{per_score[k]}" for k in classes))

    loaders = {
        "train": make_loader(splits["train"], config.patches_dir, config, True, device),
        "val": make_loader(splits["val"], config.patches_dir, config, False, device),
    }
    if config.init_checkpoint is not None:
        model, init_meta = load_checkpoint(config.init_checkpoint)
        if init_meta["backbone"] != config.backbone or list(init_meta["classes"]) != list(classes):
            raise ValueError(
                f"{config.init_checkpoint} is {init_meta['backbone']} with classes {init_meta['classes']}, "
                f"this run needs {config.backbone} with {list(classes)}"
            )
        model.train().to(device)
        log(f"  starting from {config.init_checkpoint} ({init_meta['model_version']}, epoch {init_meta.get('epoch')})")
    else:
        model = build_model(config.backbone, len(classes), config.pretrained).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    normalize = Normalize().to(device)

    class_weights = None
    if config.balance == "loss":
        counts = Counter(r["label"] for r in splits["train"])
        class_weights = torch.tensor(
            [len(splits["train"]) / (len(classes) * max(counts[c], 1)) for c in range(len(classes))],
            dtype=torch.float32,
            device=device,
        )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    use_amp = config.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    patch_spec = dataset_config.get("patch", {})
    meta_base = {
        "model_version": version,
        "task": task,
        "backbone": config.backbone,
        "classes": list(classes),
        "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "patch_size": patch_spec.get("patch_size"),
        "target_mpp": patch_spec.get("target_mpp"),
        "patch_spec": patch_spec,
    }

    history = []
    best_value, best_epoch, stale = -math.inf, -1, 0
    steps_per_epoch = len(loaders["train"])
    for epoch in range(config.epochs):
        model.train()
        started = time.time()
        loss_sum, correct, seen = 0.0, 0, 0
        for step, (images, labels, _) in enumerate(loaders["train"]):
            for group in optimizer.param_groups:
                group["lr"] = config.lr * lr_factor(epoch, step, steps_per_epoch, config)
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if device.type == "cuda":
                images = images.contiguous(memory_format=torch.channels_last)
            x = images.float()
            if config.augment:
                x = gpu_augment(stain_augment(x, config.stain_augment))
            with torch.autocast(device.type, enabled=use_amp):
                logits = model(normalize(x))
                loss = criterion(logits.float(), labels)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * labels.numel()
            correct += (logits.argmax(1) == labels).sum().item()
            seen += labels.numel()

        probs, val_loss = predict(model, normalize, loaders["val"], device, config.amp, len(classes))
        val = evaluate_split(splits["val"], probs, val_loss, classes)
        value = metric_value(val, config.select_metric)
        improved = value > best_value
        record = {
            "epoch": epoch + 1,
            "train_loss": loss_sum / max(seen, 1),
            "train_accuracy": correct / max(seen, 1),
            "lr": optimizer.param_groups[0]["lr"],
            "val_loss": val_loss,
            "val_patch": {k: val["patch"][k] for k in ("accuracy", "macro_f1", "qwk")},
            "val_slide": val["slide"] and {k: val["slide"][k] for k in ("accuracy", "macro_f1", "qwk")},
            "seconds": round(time.time() - started, 1),
        }
        history.append(record)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        log(
            f"epoch {epoch + 1:>3}/{config.epochs}  train loss {record['train_loss']:.4f} acc {record['train_accuracy']:.3f}  "
            f"val loss {val_loss:.4f} patch f1 {val['patch']['macro_f1']:.3f} qwk {val['patch']['qwk']:.3f}  "
            + (f"slide acc {val['slide']['accuracy']:.3f} qwk {val['slide']['qwk']:.3f}  " if val["slide"] else "")
            + f"{record['seconds']}s" + ("  *" if improved else "")
        )

        meta = {**meta_base, "epoch": epoch + 1, "val_metrics": val}
        save_checkpoint(run_dir / "last.pt", model, meta)
        if improved:
            best_value, best_epoch, stale = value, epoch + 1, 0
            save_checkpoint(run_dir / "best.pt", model, meta)
        else:
            stale += 1
            if config.early_stopping and stale >= config.early_stopping:
                log(f"Early stopping: no improvement in {config.early_stopping} epochs")
                break

    log(f"Best epoch {best_epoch} ({config.select_metric} = {abs(best_value):.4f})")
    # Release the persistent training workers before evaluation starts its own.
    del loaders
    evaluate_run(run_dir, config.patches_dir, ("val", "test"), device=device, amp=config.amp,
                 num_workers=config.num_workers, batch_size=config.batch_size, log=log)
    log.close()
    return run_dir


def evaluate_run(
    run_dir: Path,
    patches_dir: Path,
    split_names=("val", "test"),
    checkpoint: str = "best.pt",
    device: torch.device | None = None,
    amp: bool = True,
    num_workers: int = 4,
    batch_size: int = 128,
    log=print,
) -> dict:
    device = device or resolve_device("auto")
    model, meta = load_checkpoint(run_dir / checkpoint, device)
    normalize = Normalize(meta["normalization"]["mean"], meta["normalization"]["std"]).to(device)
    rows = read_manifest(patches_dir)
    eval_config = TrainConfig(patches_dir=patches_dir, batch_size=batch_size, num_workers=num_workers, augment=False)

    classes = tuple(meta["classes"])
    results = {"model_version": meta["model_version"], "checkpoint": checkpoint, "epoch": meta["epoch"]}
    for split in split_names:
        part = [r for r in rows if r["split"] == split]
        if not part:
            log(f"{split}: no patches, skipped")
            continue
        loader = make_loader(part, patches_dir, eval_config, False, device)
        probs, loss = predict(model, normalize, loader, device, amp, len(classes))
        metrics = evaluate_split(part, probs, loss, classes)
        results[split] = metrics
        write_predictions(run_dir, split, part, probs, classes)
        log(
            f"\n{split}: patch acc {metrics['patch']['accuracy']:.3f} f1 {metrics['patch']['macro_f1']:.3f} "
            f"qwk {metrics['patch']['qwk']:.3f}"
        )
        if metrics["slide"] is None:
            log("patch-level confusion matrix:\n" + format_confusion(metrics["patch"]["confusion_matrix"], classes))
            continue
        log(
            f"{split}: slide acc {metrics['slide']['accuracy']:.3f} "
            f"f1 {metrics['slide']['macro_f1']:.3f} qwk {metrics['slide']['qwk']:.3f} "
            f"({metrics['slide']['n']} slides)"
        )
        log("slide-level confusion matrix:\n" + format_confusion(metrics["slide"]["confusion_matrix"], classes))
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--epochs", type=int, help="override [train].epochs")
    parser.add_argument("--batch-size", type=int, dest="batch_size", help="override [train].batch_size")
    parser.add_argument("--device", help="override [train].device: cuda, cpu or auto")
    parser.add_argument("--run-name", dest="run_name", help="fixed run directory name")
    args = parser.parse_args(argv)
    config = TrainConfig.load(
        args.config, epochs=args.epochs, batch_size=args.batch_size, device=args.device, run_name=args.run_name
    )
    run_dir = train(config)
    print(f"\nRun saved to {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
