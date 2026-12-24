"""Slide-level HER2 score by multiple instance learning (MIL) on frozen patch features.

    python -m ml mil features --patches ../data/adel_patches --encoder phikon --weights ../models/phikon/model.safetensors
    python -m ml mil features --patches ../data/adel_patches --encoder her2 --weights ../runs/her2-nabi-1/best.pt
    python -m ml mil train --patches ../data/adel_patches --external ../data/her2match_patches --run ../runs/her2-mil-1

ADEL has one score per slide. Giving it to every patch, as ``ml train`` does,
labels stroma and fat as tumour of that score. Here a slide is a bag of patches
with one label, and gated attention (Ilse et al., ICML 2018) learns which
patches matter, so neither patch labels nor a tumour model are needed.

``features`` stores one vector per patch: Phikon (ViT-B/16 pretrained on
histology, https://huggingface.co/owkin/phikon, Owkin non-commercial licence)
or the penultimate layer of a HER2 patch classifier of ``ml train``.

``train`` compares feature sets and poolings (attention, plain mean) by
repeated stratified 5-fold cross-validation over the train and val slides, with
a fixed number of epochs. The variant with the best cross-validated QWK is
chosen there; its fold models are averaged and scored once on the test slides
and on the external dataset. The other variants are not scored on either.

    python -m ml mil features --patches ../data/adel_patches --encoder phikon --weights ... --view hnorm --copies 4
    python -m ml mil adapt --patches ../data/adel_patches --second ../data/nabi_patches \\
        --external ../data/her2match_patches --run ../runs/her2-mil-2

A model trained on ADEL alone does not carry over to other labs, whose
haematoxylin is paler and of another hue. ``--view`` changes the stain before
the encoder: ``raw`` leaves it, ``hnorm`` redraws every patch from its
haematoxylin and DAB densities with the haematoxylin of the slide scaled to a
fixed level, ``dab`` keeps the DAB density alone. DAB is never normalised: it is
the HER2 signal. ``--copies`` adds copies with random stain, brightness and blur
changes, used in training only.

``adapt`` chooses the view on a second lab, not on the external one: ADEL
cross-validation models are scored on bags of HER2-IHC-40x (NABI) patches of the
same score, and the view with the best mean of both QWKs wins. The final model
is trained on both labs with that view. It and the ADEL-only model with the same
view are then scored on the test slides and on the external dataset.

    python -m ml mil ink --reference ../data/adel_patches ../data/nabi_patches --apply ../data/her2match_patches

Surgical margin inks (red, orange, yellow, green, blue) look like strong DAB to
the model. ``ink`` learns which colours H-DAB staining gives from the reference
datasets (train and val, 99.9 % of the stained pixels) and stores for every patch
the share of pixels of any other colour; ``--max-foreign 0.02`` then drops the
patches with more than 2 %.

    python -m ml mil export --run ../runs/her2-mil-1 --weights ../models/phikon/model.safetensors \\
        --colours ../data/adel_patches/features/normal_colours.npy --out ../models/her2-mil.pt

One file for the worker: encoder, MIL models and ink filter (``MilScorer``).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import vit_b_16

from ml.dinov2 import dinov2_from_hf, dinov2_from_timm
from ml.her2match import SCORES
from ml.metrics import confusion_matrix, format_confusion, quadratic_weighted_kappa, summarize
from ml.model import Normalize, load_checkpoint, resolve_device
from ml.train import TrainConfig, make_loader, read_manifest, seed_everything

ENCODERS = ("phikon", "her2", "phikon-v2", "midnight", "virchow2", "pathryoshka-b")
POOLINGS = ("attention", "mean")
VIEWS = ("raw", "hnorm", "dab")
# Ruifrok & Johnston (2001) H-DAB: haematoxylin, DAB, and a third vector orthogonal to both.
_H = np.array([0.650, 0.704, 0.286])
_DAB = np.array([0.268, 0.570, 0.776])
_UNMIX = np.linalg.inv(np.stack([v / np.linalg.norm(v) for v in (_H, _DAB, np.cross(_H, _DAB))]))
# Haematoxylin density (log10) that the 95th percentile of a slide is scaled to by "hnorm".
H_LEVEL = 0.5


# ---------------------------------------------------------------------------
# Patch features


def read_safetensors(path: Path) -> dict[str, torch.Tensor]:
    """float32 tensors of a .safetensors file (8-byte header length, JSON header, raw data)."""
    data = path.read_bytes()
    n = int.from_bytes(data[:8], "little")
    out = {}
    for name, info in json.loads(data[8 : 8 + n]).items():
        if name == "__metadata__":
            continue
        if info["dtype"] != "F32":
            raise ValueError(f"{path}: {name} is {info['dtype']}, expected F32")
        a, b = info["data_offsets"]
        array = np.frombuffer(data, "<f4", (b - a) // 4, 8 + n + a).reshape(info["shape"])
        out[name] = torch.from_numpy(array.copy())
    return out


def vit_from_hf(state: dict[str, torch.Tensor]) -> nn.Module:
    """torchvision ViT-B/16 returning the class token, from Hugging Face ViTModel weights."""
    state = {k.removeprefix("vit."): v for k, v in state.items() if "pooler" not in k}
    new = {
        "class_token": state["embeddings.cls_token"],
        "encoder.pos_embedding": state["embeddings.position_embeddings"],
    }
    for p in ("weight", "bias"):
        new[f"conv_proj.{p}"] = state[f"embeddings.patch_embeddings.projection.{p}"]
        new[f"encoder.ln.{p}"] = state[f"layernorm.{p}"]
        for i in range(12):
            src, dst = f"encoder.layer.{i}", f"encoder.layers.encoder_layer_{i}"
            new[f"{dst}.ln_1.{p}"] = state[f"{src}.layernorm_before.{p}"]
            new[f"{dst}.ln_2.{p}"] = state[f"{src}.layernorm_after.{p}"]
            new[f"{dst}.self_attention.in_proj_{p}"] = torch.cat(
                [state[f"{src}.attention.attention.{q}.{p}"] for q in ("query", "key", "value")]
            )
            new[f"{dst}.self_attention.out_proj.{p}"] = state[f"{src}.attention.output.dense.{p}"]
            new[f"{dst}.mlp.0.{p}"] = state[f"{src}.intermediate.dense.{p}"]
            new[f"{dst}.mlp.3.{p}"] = state[f"{src}.output.dense.{p}"]
    model = vit_b_16(weights=None)
    model.heads = nn.Identity()
    model.load_state_dict(new)
    return model


def load_encoder(name: str, weights: Path, device: torch.device) -> tuple[nn.Module, int | None]:
    """Encoder of uint8 NCHW batches, and the side its input is resized to (None: as is)."""
    if name == "phikon":
        # ImageNet mean/std, as in the preprocessor_config.json of the model.
        return nn.Sequential(Normalize(), vit_from_hf(read_safetensors(weights))).to(device).eval(), 224
    if name == "phikon-v2":
        return nn.Sequential(Normalize(), dinov2_from_hf(read_safetensors(weights), 16)).to(device).eval(), 224
    if name == "midnight":
        # Class token + mean patch token and 0.5 normalisation, as its model card says.
        half = Normalize([0.5] * 3, [0.5] * 3)
        return nn.Sequential(half, dinov2_from_hf(read_safetensors(weights), 24, True)).to(device).eval(), 224
    if name == "virchow2":
        # Class token + mean patch token, as its model card says.
        model = dinov2_from_timm(read_safetensors(weights), 16, True)
        return nn.Sequential(Normalize(), model).to(device).eval(), 224
    if name == "pathryoshka-b":
        return nn.Sequential(Normalize(), dinov2_from_timm(read_safetensors(weights), 12)).to(device).eval(), 224
    model, meta = load_checkpoint(weights, device)
    if not hasattr(model, "fc"):
        raise ValueError(f"{weights}: only ResNet checkpoints are supported")
    model.fc = nn.Identity()
    norm = Normalize(meta["normalization"]["mean"], meta["normalization"]["std"])
    return nn.Sequential(norm, model).to(device).eval(), None


def feature_name(encoder: str, view: str, copies: int = 0) -> str:
    return encoder + (f"-{view}" if view != "raw" else "") + (f"-aug{copies}" if copies else "")


def densities(x: torch.Tensor) -> torch.Tensor:
    """(n, 3, h, w) haematoxylin, DAB and residual densities (log10) of an RGB batch 0-255."""
    od = -torch.log10(x.float().clamp(1, 255) / 255)
    return torch.einsum("nchw,cd->ndhw", od, torch.as_tensor(_UNMIX, dtype=od.dtype, device=od.device))


def compose(h: torch.Tensor, dab: torch.Tensor) -> torch.Tensor:
    """RGB batch 0-255 with these haematoxylin and DAB densities (n, h, w)."""
    stains = [torch.as_tensor(v / np.linalg.norm(v), dtype=h.dtype, device=h.device) for v in (_H, _DAB)]
    od = h.unsqueeze(1) * stains[0].view(1, 3, 1, 1) + dab.unsqueeze(1) * stains[1].view(1, 3, 1, 1)
    return 255 * 10 ** (-od)


def apply_view(x: torch.Tensor, view: str, h_scale: torch.Tensor) -> torch.Tensor:
    """The stain view of an RGB batch; ``h_scale`` is the factor of each patch (used by "hnorm")."""
    if view == "raw":
        return x.float()
    d = densities(x).clamp_min(0)
    h = torch.zeros_like(d[:, 0]) if view == "dab" else d[:, 0] * h_scale.view(-1, 1, 1)
    return compose(h, d[:, 1])


def jitter(x: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """Random stain, brightness and blur of each patch of an RGB batch 0-255, as another lab could give."""
    n, dev = len(x), x.device

    def normal(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=rng).to(dev)

    od = -torch.log10(x.clamp(1, 255) / 255)
    unmix = torch.as_tensor(_UNMIX, dtype=od.dtype, device=dev)
    d = torch.einsum("nchw,cd->ndhw", od, unmix)
    # Haematoxylin varies a lot between labs; DAB carries the score, so it changes little.
    gain = torch.stack([(0.35 * normal(n)).exp(), (0.08 * normal(n)).exp(), (0.35 * normal(n)).exp()], 1)
    od = torch.einsum("nchw,cd->ndhw", d * gain[:, :, None, None], torch.linalg.inv(unmix))
    od = od * (1 + 0.06 * normal(n, 3))[:, :, None, None]
    x = (255 * 10 ** (-od)) * (1 - 0.04 * normal(n).abs()).view(-1, 1, 1, 1)
    blurred = nn.functional.avg_pool2d(nn.functional.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
    mix = (normal(n) - 0.3).clamp(0, 1).view(-1, 1, 1, 1)
    return ((1 - mix) * x + mix * blurred).clamp(0, 255)


@torch.no_grad()
def haematoxylin_scales(loader, group: np.ndarray, device: torch.device) -> np.ndarray:
    """Factor of each patch that brings the 95th percentile of its slide's haematoxylin to H_LEVEL."""
    ids, index_of = np.unique(group, return_inverse=True)
    bins = 200
    hist = torch.zeros(len(ids), bins, device=device)
    for images, _, index in loader:
        d = densities(images[:, :, ::4, ::4].to(device))
        h, tissue = d[:, 0], d.clamp_min(0).sum(1) > 0.08
        b = (h.clamp(0, 1.999) * bins / 2).long()
        g = torch.as_tensor(index_of[index.numpy()], device=device).view(-1, 1, 1).expand_as(b)
        hist.view(-1).index_add_(0, (g * bins + b)[tissue], torch.ones(int(tissue.sum()), device=device))
    cumulative = hist.cumsum(1) / hist.sum(1, keepdim=True).clamp_min(1)
    level = ((cumulative < 0.95).sum(1).float() + 0.5) * 2 / bins
    return (H_LEVEL / level).clamp(0.4, 3).cpu().numpy()[index_of]


def encode_images(model: nn.Module, x: torch.Tensor, side: int | None) -> torch.Tensor:
    """Features of a float RGB batch 0-255, resized to the input side of the encoder."""
    if side and x.shape[-1] != side:
        x = nn.functional.interpolate(x, size=(side, side), mode="bicubic", antialias=True).clamp(0, 255)
    with torch.autocast(x.device.type, enabled=x.device.type == "cuda"):
        return model(x).float()


@torch.no_grad()
def extract(
    patches: Path, encoder: str, weights: Path, device: str = "auto", batch_size: int = 256, num_workers: int = 8,
    view: str = "raw", copies: int = 0,
) -> Path:
    """Features (patches, dim), or (patches, 1 + copies, dim) with the unchanged patch first."""
    dev = resolve_device(device)
    rows = read_manifest(patches)
    # HER2-IHC-40x does not say which slide a patch is from: -1, one group for the whole dataset.
    slide = np.array([-1 if r["slide_id"] is None else r["slide_id"] for r in rows])
    model, side = load_encoder(encoder, weights, dev)
    config = TrainConfig(patches_dir=patches, batch_size=batch_size, num_workers=num_workers, augment=False)
    loader = make_loader(rows, patches, config, False, dev)
    scales = haematoxylin_scales(loader, slide, dev) if view == "hnorm" else np.ones(len(rows))
    rng = torch.Generator().manual_seed(0)

    def encode(x: torch.Tensor) -> np.ndarray:
        return encode_images(model, x, side).cpu().numpy()

    features = None
    for images, _, index in loader:
        x = images.to(dev, non_blocking=True).float()
        scale = torch.as_tensor(scales[index.numpy()], dtype=torch.float32, device=dev)
        # Stain changes come before the view: normalisation has to undo what it can of them.
        f = [encode(apply_view(x, view, scale))]
        f += [encode(apply_view(jitter(x, rng), view, scale)) for _ in range(copies)]
        f = np.stack(f, 1) if copies else f[0]
        if features is None:
            features = np.zeros((len(rows), *f.shape[1:]), np.float16)
        features[index.numpy()] = f
    if not np.isfinite(features).all():
        raise ValueError("Features are not finite in float16")
    out = patches / "features" / f"{feature_name(encoder, view, copies)}.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez(
        out,
        features=features,
        slide_id=slide,
        label=np.array([r["label"] for r in rows]),
        split=np.array([r["split"] for r in rows]),
        path=np.array([r["path"] for r in rows]),
        weights=str(weights),
    )
    return out


# ---------------------------------------------------------------------------
# Colours that are not H-DAB: margin inks, glass edges

INK_BINS = 64


def colour_bins(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bin of the optical density direction of every 4th pixel, and whether it is dense enough to have a hue."""
    od = -torch.log10(images[:, :, ::4, ::4].float().clamp(1, 255) / 255)
    share = od / od.sum(1, keepdim=True).clamp_min(1e-6)
    red, blue = ((share[:, c] * INK_BINS).long().clamp(0, INK_BINS - 1) for c in (0, 2))
    return red * INK_BINS + blue, od.norm(dim=1) > 0.35


def foreign_share(images: torch.Tensor, normal: torch.Tensor) -> torch.Tensor:
    """Share of the pixels of each patch that have a colour H-DAB staining does not give."""
    bins, stained = colour_bins(images)
    return (stained & ~normal[bins]).float().mean((1, 2))


@torch.no_grad()
def find_ink(
    reference: list[Path], apply: list[Path], quantile: float = 0.999, device: str = "auto",
    batch_size: int = 256, num_workers: int = 8,
) -> dict[str, np.ndarray]:
    """Writes features/foreign.npy (share of foreign pixels per patch, manifest order) for every dataset."""
    dev = resolve_device(device)

    def loader(root: Path, rows: list[dict]):
        config = TrainConfig(patches_dir=root, batch_size=batch_size, num_workers=num_workers, augment=False)
        return make_loader(rows, root, config, False, dev)

    # Every reference lab weighs the same, whatever its number of patches.
    total = torch.zeros(INK_BINS**2, dtype=torch.float64, device=dev)
    for root in reference:
        count = torch.zeros_like(total)
        for images, _, _ in loader(root, [r for r in read_manifest(root) if r["split"] != "test"]):
            bins, stained = colour_bins(images.to(dev))
            count += torch.bincount(bins[stained], minlength=INK_BINS**2)
        total += count / count.sum() / len(reference)
    order = total.argsort(descending=True)
    normal = torch.zeros(INK_BINS**2, dtype=torch.bool, device=dev)
    normal[order[: int((total[order].cumsum(0) < quantile).sum()) + 1]] = True
    normal &= total > 0

    (reference[0] / "features").mkdir(exist_ok=True)
    np.save(reference[0] / "features" / "normal_colours.npy", normal.cpu().numpy())

    out = {}
    for root in [*reference, *apply]:
        rows = read_manifest(root)
        foreign = np.zeros(len(rows), np.float32)
        for images, _, index in loader(root, rows):
            foreign[index.numpy()] = foreign_share(images.to(dev), normal).cpu().numpy()
        (root / "features").mkdir(exist_ok=True)
        np.save(root / "features" / "foreign.npy", foreign)
        out[root.name] = foreign
    return out


# ---------------------------------------------------------------------------
# Bags and model


@dataclass
class Bags:
    x: torch.Tensor  # (copies, slides, patches, features), zero padded; copy 0 is the unchanged one
    mask: torch.Tensor  # (slides, patches), True where there is a patch
    label: np.ndarray
    slide_id: np.ndarray
    split: np.ndarray
    pos: torch.Tensor | None = None  # (slides, patches, 2) where on the slide each patch is


def patch_position(path: str) -> tuple[float, float]:
    """Level-0 position from the file name; patches of other tiles of an ADEL slide are far away."""
    parts = Path(path).stem.split("_")
    x, y = float(parts[-2]), float(parts[-1])
    return (x + 1e5 * int(parts[-3]), y) if parts[0] == "HER2" else (x, y)


def load_bags(
    patches: Path, encoders: tuple[str, ...], device: torch.device, group: int | None = None,
    max_foreign: float | None = None,
) -> dict[str, Bags]:
    """Bags of every feature set; slides are in the same order in each.

    With ``group``, bags are random groups of that many patches of one label
    instead of slides (HER2-IHC-40x labels patches and has no slide ids).
    With ``max_foreign``, patches with a larger share of non-H-DAB pixels are dropped.
    """
    out = {}
    clean = None if max_foreign is None else np.load(patches / "features" / "foreign.npy") <= max_foreign
    for encoder in encoders:
        with np.load(patches / "features" / f"{encoder}.npz") as data:
            f, slide, label, split = (data[k] for k in ("features", "slide_id", "label", "split"))
            path = data["path"] if "path" in data and not group else None
        if clean is not None:
            if set(slide) != set(slide[clean]):
                raise ValueError(f"{patches}: a slide has no patch without ink")
            f, slide, label, split = f[clean], slide[clean], label[clean], split[clean]
            path = None if path is None else path[clean]
        if group:
            slide = np.zeros(len(label), int)
            start = 1
            for c in np.unique(label):
                i = np.random.default_rng(int(c)).permutation(np.flatnonzero(label == c))
                n = max(1, len(i) // group)
                slide[i] = start + np.arange(len(i)) % n
                start += n
            split = np.full(len(label), "train")
        if (slide == -1).any():
            raise ValueError(f"{patches}: slide ids are needed")
        f = f[:, None] if f.ndim == 2 else f
        ids = np.unique(slide)
        index = [np.flatnonzero(slide == s) for s in ids]
        for i in index:
            if len(set(label[i])) > 1 or len(set(split[i])) > 1:
                raise ValueError(f"{patches}: a slide with several labels or splits")
        x = torch.zeros(f.shape[1], len(ids), max(map(len, index)), f.shape[2])
        mask = torch.zeros(x.shape[1:3], dtype=torch.bool)
        for k, i in enumerate(index):
            x[:, k, : len(i)] = torch.from_numpy(f[i].astype(np.float32)).transpose(0, 1)
            mask[k, : len(i)] = True
        pos = None
        if path is not None:
            xy = torch.tensor([patch_position(str(p)) for p in path])
            pos = torch.zeros(*mask.shape, 2)
            for k, i in enumerate(index):
                pos[k, : len(i)] = xy[i]
            pos = pos.to(device)
        first = [i[0] for i in index]
        out[encoder] = Bags(x.to(device), mask.to(device), label[first], ids, split[first], pos)
    return out


def join(a: Bags, b: Bags) -> Bags:
    """The bags of a, then those of b."""
    n = max(a.mask.shape[1], b.mask.shape[1])
    pad = nn.functional.pad
    x = torch.cat([pad(v.x, (0, 0, 0, n - v.x.shape[2])) for v in (a, b)], 1)
    mask = torch.cat([pad(v.mask, (0, n - v.mask.shape[1])) for v in (a, b)])
    return Bags(x, mask, *(np.concatenate([getattr(a, k), getattr(b, k)]) for k in ("label", "slide_id", "split")))


class MIL(nn.Module):
    def __init__(self, dim: int, classes: int, pooling: str, hidden: int = 128, dropout: float = 0.4) -> None:
        super().__init__()
        self.pooling = pooling
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        self.embed = nn.Sequential(nn.Dropout(0.1), nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.v, self.u, self.w = nn.Linear(hidden, 64), nn.Linear(hidden, 64), nn.Linear(64, 1)
        self.head = nn.Linear(hidden, classes)

    def fit_scale(self, x: torch.Tensor, mask: torch.Tensor) -> None:
        values = x[mask]
        self.mean.copy_(values.mean(0))
        self.std.copy_(values.std(0).clamp_min(1e-3))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits per slide and the weight of each patch (sums to 1 over a slide)."""
        h = self.embed((x - self.mean) / self.std)
        if self.pooling == "attention":
            score = self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h))).squeeze(-1)
        else:
            score = torch.zeros(mask.shape, device=x.device)
        a = torch.softmax(score.masked_fill(~mask, -1e9), dim=1)
        return self.head((a.unsqueeze(-1) * h).sum(1)), a


@dataclass
class MilConfig:
    folds: int = 5
    repeats: int = 3
    epochs: int = 40
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-2
    # Patches drawn from each slide at every step; all are used for prediction.
    bag_size: int = 128
    # Share of the bags cut to a compact area of 4 .. bag_size patches, as a small ROI is.
    small: float = 0.0
    # Weight of the squared distance between cumulative class probabilities: far misses cost more.
    ordinal: float = 0.0
    seed: int = 42


def stratified_folds(labels: np.ndarray, folds: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros(len(labels), int)
    start = 0
    for c in np.unique(labels):
        i = rng.permutation(np.flatnonzero(labels == c))
        out[i] = (np.arange(len(i)) + start) % folds
        start += len(i)
    return out


def area_order(bags: Bags, slides: torch.Tensor, centre: torch.Tensor) -> torch.Tensor:
    """Patches of each slide by the distance to its patch ``centre``; padding comes last."""
    pos, row = bags.pos[slides], torch.arange(len(slides), device=slides.device)
    distance = (pos - pos[row, centre][:, None]).square().sum(-1)
    return distance.masked_fill(~bags.mask[slides], torch.inf).argsort(1)


def fit(bags: Bags, index: np.ndarray, classes: int, pooling: str, config: MilConfig, seed: int) -> MIL:
    seed_everything(seed)
    device = bags.x.device
    index = torch.as_tensor(index, device=device)
    y = torch.as_tensor(bags.label, device=device).long()
    model = MIL(bags.x.shape[3], classes, pooling).to(device)
    model.fit_scale(bags.x[0, index], bags.mask[index])
    counts = torch.bincount(y[index], minlength=classes).clamp_min(1)
    loss_fn = nn.CrossEntropyLoss(weight=len(index) / (classes * counts), label_smoothing=0.05)
    steps = -(-len(index) // config.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, config.lr, total_steps=config.epochs * steps, pct_start=0.1)
    model.train()
    for _ in range(config.epochs):
        for b in index[torch.randperm(len(index), device=device)].split(config.batch_size):
            # A random subset of the real patches of each slide.
            order = torch.rand(len(b), bags.mask.shape[1], device=device).masked_fill(~bags.mask[b], 2)
            pick = order.argsort(1)[:, : config.bag_size]
            keep = torch.ones_like(pick, dtype=torch.bool)
            if config.small:
                small = torch.rand(len(b), device=device) < config.small
                near = area_order(bags, b, order.argmin(1))[:, : config.bag_size]
                pick = torch.where(small[:, None], near, pick)
                size = 4 * (config.bag_size / 4) ** torch.rand(len(b), device=device)
                keep = ~small[:, None] | (torch.arange(pick.shape[1], device=device) < size[:, None])
            copy = torch.randint(len(bags.x), (len(b), 1), device=device) if len(bags.x) > 1 else 0
            x, mask = bags.x[copy, b[:, None], pick], bags.mask[b[:, None], pick] & keep
            logits = model(x, mask)[0]
            loss = loss_fn(logits, y[b])
            if config.ordinal:
                target = nn.functional.one_hot(y[b], classes).float()
                gap = (torch.softmax(logits, 1) - target).cumsum(1)
                loss = loss + config.ordinal * gap.square().sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
    return model.eval()


@torch.no_grad()
def predict_bags(model: MIL, bags: Bags, index: np.ndarray) -> np.ndarray:
    return np.concatenate([
        torch.softmax(model(bags.x[0, b], bags.mask[b])[0], 1).cpu().numpy()
        for b in torch.as_tensor(index, device=bags.x.device).split(16)
    ])


def qwk_interval(y: np.ndarray, pred: np.ndarray, classes: int, n: int = 2000) -> list[float]:
    """95 % bootstrap interval over slides."""
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(y), (n, len(y)))
    values = [quadratic_weighted_kappa(confusion_matrix(y[d], pred[d], classes)) for d in draws]
    return [round(float(v), 3) for v in np.percentile(values, [2.5, 97.5])]


def cross_validate(
    bags: Bags, develop: np.ndarray, folds: list[np.ndarray], classes: list[str], pooling: str, config: MilConfig,
    extra: np.ndarray | None = None,
) -> tuple[dict, list[MIL]]:
    """Metrics on the held-out folds and all fold models; ``extra`` bags are in every training fold."""
    models, per_repeat = [], []
    oof = np.zeros((len(develop), len(classes)))
    extra = np.zeros(0, int) if extra is None else extra
    for r, fold in enumerate(folds):
        probs = np.zeros_like(oof)
        for k in range(config.folds):
            index = np.concatenate([develop[fold != k], extra])
            models.append(fit(bags, index, len(classes), pooling, config, config.seed + 100 * r + k))
            probs[fold == k] = predict_bags(models[-1], bags, develop[fold == k])
        per_repeat.append(summarize(bags.label[develop], probs.argmax(1), classes))
        oof += probs / len(folds)
    result = {
        **{f"{m}_mean": float(np.mean([p[m] for p in per_repeat])) for m in ("accuracy", "macro_f1", "qwk")},
        "qwk_sd_repeats": float(np.std([p["qwk"] for p in per_repeat])),
        "averaged": summarize(bags.label[develop], oof.argmax(1), classes),
    }
    return result, models


def score_bags(
    run: Path, name: str, models: list[MIL], bags: Bags, index: np.ndarray, classes: list[str]
) -> dict:
    """Metrics of the averaged models; writes predictions_<name>.csv and prints the confusion matrix."""
    probs = np.mean([predict_bags(m, bags, index) for m in models], axis=0)
    truth, pred = bags.label[index], probs.argmax(1)
    m = {**summarize(truth, pred, classes), "qwk_ci95": qwk_interval(truth, pred, len(classes))}
    with (run / f"predictions_{name}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["slide_id", "score", "pred_score", *[f"prob_{c}" for c in classes]])
        for s, t, p, pr in zip(bags.slide_id[index], truth, pred, probs):
            writer.writerow([s, classes[t], classes[p], *[f"{v:.4f}" for v in pr]])
    print(f"\n{name}: {m['n']} slides, accuracy {m['accuracy']:.3f}, macro-F1 {m['macro_f1']:.3f}, "
          f"QWK {m['qwk']:.3f} (95% CI {m['qwk_ci95'][0]:.2f}-{m['qwk_ci95'][1]:.2f})")
    print(format_confusion(m["confusion_matrix"], classes), flush=True)
    return m


def read_classes(*datasets: Path) -> list[str]:
    # `ml prepare` (HER2match) does not list them: its labels are always the four HER2 scores.
    found = [json.loads((d / "config.json").read_text(encoding="utf-8")).get("classes", list(SCORES)) for d in datasets]
    if any(c != found[0] for c in found):
        raise ValueError(f"Datasets with different classes: {found}")
    return found[0]


def save_models(path: Path, features: str, pooling: str, classes: list[str], models: list[MIL]) -> None:
    states = [{k: v.cpu() for k, v in m.state_dict().items()} for m in models]
    torch.save({"format": "her2-mil-1", "encoder": features, "pooling": pooling, "classes": classes,
                "models": states}, path)


def train_mil(
    patches: Path, external: Path | None, run: Path, config: MilConfig,
    encoders: tuple[str, ...] = ("phikon", "her2"), device: str = "auto", max_foreign: float | None = None,
) -> dict:
    dev = resolve_device(device)
    classes = read_classes(patches, *([external] if external else []))
    if (run / "metrics.json").exists():
        raise FileExistsError(f"{run} already has results")
    run.mkdir(parents=True, exist_ok=True)

    data = load_bags(patches, encoders, dev, max_foreign=max_foreign)
    ref = data[encoders[0]]
    develop = np.flatnonzero(ref.split != "test")
    test = np.flatnonzero(ref.split == "test")
    folds = [stratified_folds(ref.label[develop], config.folds, config.seed + r) for r in range(config.repeats)]

    report: dict = {"config": asdict(config), "max_foreign": max_foreign, "develop_slides": len(develop), "cv": {}}
    best = None
    for encoder in encoders:
        for pooling in POOLINGS:
            result, models = cross_validate(data[encoder], develop, folds, classes, pooling, config)
            name = f"{encoder}/{pooling}"
            report["cv"][name] = result
            print(f"CV {name:<17} accuracy {result['accuracy_mean']:.3f}  macro-F1 {result['macro_f1_mean']:.3f}  "
                  f"QWK {result['qwk_mean']:.3f} (sd over repeats {result['qwk_sd_repeats']:.3f})", flush=True)
            if best is None or result["qwk_mean"] > best[0]:
                best = (result["qwk_mean"], encoder, pooling, models)

    _, encoder, pooling, models = best
    report["selected"] = {"encoder": encoder, "pooling": pooling, "models": len(models)}
    print(f"\nSelected by cross-validation: {encoder}/{pooling}, {len(models)} models averaged")
    if len(test):
        report["test"] = score_bags(run, "test", models, data[encoder], test, classes)
    if external is not None:
        bags = load_bags(external, (encoder,), dev, max_foreign=max_foreign)[encoder]
        report["external"] = score_bags(run, "external", models, bags, np.arange(len(bags.label)), classes)
    save_models(run / "best.pt", encoder, pooling, classes, models)
    (run / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Inference


BUNDLE_FORMAT = "her2-mil-bundle-1"


def export_bundle(run: Path, weights: Path, colours: Path, out: Path, max_foreign: float = 0.02) -> None:
    """Everything the worker needs in one file. Only unnormalised Phikon features are supported."""
    mil = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    if mil["encoder"] not in ("phikon", "phikon-aug4"):
        raise ValueError(f"{run} uses {mil['encoder']} features, which the worker cannot compute")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": BUNDLE_FORMAT,
            "model_version": run.name,
            "encoder": "phikon",
            "classes": mil["classes"],
            "patch_size": 256,
            "target_mpp": 0.5,
            "pooling": mil["pooling"],
            "models": mil["models"],
            "phikon": vit_from_hf(read_safetensors(weights)).state_dict(),
            "normal_colours": torch.from_numpy(np.load(colours)),
            "max_foreign": max_foreign,
        },
        out,
    )


@dataclass
class BagScore:
    probs: np.ndarray  # class probabilities of the slide or ROI
    patch_probs: np.ndarray  # (patches, classes): the score each patch would get on its own
    attention: np.ndarray  # (patches,), sums to 1


class MilScorer:
    """Patches in, HER2 score of the whole bag out."""

    def __init__(self, path: Path, device: torch.device) -> None:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("format") != BUNDLE_FORMAT:
            raise ValueError(f"{path} is not a HER2 MIL bundle (python -m ml mil export)")
        self.device = device
        self.meta = {k: data[k] for k in ("model_version", "classes", "patch_size", "target_mpp", "max_foreign")}
        vit = vit_b_16(weights=None)
        vit.heads = nn.Identity()
        vit.load_state_dict(data["phikon"])
        self.encoder = nn.Sequential(Normalize(), vit).to(device).eval()
        self.normal = data["normal_colours"].to(device)
        self.models = []
        for state in data["models"]:
            model = MIL(state["mean"].numel(), len(data["classes"]), data["pooling"])
            model.load_state_dict(state)
            self.models.append(model.to(device).eval())

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> tuple[torch.Tensor, np.ndarray]:
        """Features of a uint8 NCHW batch, and which patches have margin ink."""
        ink = foreign_share(images, self.normal) > self.meta["max_foreign"]
        return encode_images(self.encoder, images.float(), 224), ink.cpu().numpy()

    @torch.no_grad()
    def score(self, features: torch.Tensor) -> BagScore:
        x = features.unsqueeze(0).to(self.device)
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=self.device)
        probs, patches, attention = [], [], []
        for model in self.models:
            logits, a = model(x, mask)
            probs.append(torch.softmax(logits[0], 0))
            attention.append(a[0])
            patches.append(torch.softmax(model.head(model.embed((x[0] - model.mean) / model.std)), 1))
        mean = [torch.stack(v).mean(0).cpu().numpy() for v in (probs, patches, attention)]
        return BagScore(*mean)


def adapt(
    patches: Path, second: Path, external: Path, run: Path, config: MilConfig, features: tuple[str, ...],
    group: int = 40, device: str = "auto", max_foreign: float | None = None,
) -> dict:
    """Pick a stain view on a second lab, train on both labs, then score the external dataset.

    ``features`` are the feature sets of ``patches``; the other two datasets only
    need the unchanged copy, so their sets may lack the ``-aug`` suffix.
    """
    dev = resolve_device(device)
    classes = read_classes(patches, second, external)
    if (run / "metrics.json").exists():
        raise FileExistsError(f"{run} already has results")
    run.mkdir(parents=True, exist_ok=True)

    def other(root: Path, name: str, group: int | None = None) -> Bags:
        if not (root / "features" / f"{name}.npz").exists():
            name = name.split("-aug")[0]
        return load_bags(root, (name,), dev, group, max_foreign)[name]

    report: dict = {"config": asdict(config), "max_foreign": max_foreign, "second": second.name, "group": group, "views": {}}
    best = None
    for name in features:
        bags = load_bags(patches, (name,), dev, max_foreign=max_foreign)[name]
        develop = np.flatnonzero(bags.split != "test")
        folds = [stratified_folds(bags.label[develop], config.folds, config.seed + r) for r in range(config.repeats)]
        cv, models = cross_validate(bags, develop, folds, classes, "attention", config)
        lab2 = other(second, name, group)
        probs = np.mean([predict_bags(m, lab2, np.arange(len(lab2.label))) for m in models], axis=0)
        transfer = summarize(lab2.label, probs.argmax(1), classes)
        mean = (cv["qwk_mean"] + transfer["qwk"]) / 2
        report["views"][name] = {"cv": cv, "second_lab": transfer, "mean_qwk": mean}
        print(f"{name:<18} CV QWK {cv['qwk_mean']:.3f} acc {cv['accuracy_mean']:.3f}   "
              f"{second.name} QWK {transfer['qwk']:.3f} acc {transfer['accuracy']:.3f}   mean {mean:.3f}", flush=True)
        if best is None or mean > best[0]:
            best = (mean, name, bags, develop, folds, models)
    _, name, bags, develop, folds, single = best
    report["selected"] = name
    print(f"\nSelected on {patches.name} + {second.name}: {name}")

    lab2 = load_bags(second, (name,), dev, group, max_foreign) if (second / "features" / f"{name}.npz").exists() else None
    if lab2 is None:
        raise FileNotFoundError(f"{second} needs the feature set {name} to be trained on")
    joined = join(bags, lab2[name])
    extra = np.arange(len(bags.label), len(joined.label))
    cv, both = cross_validate(joined, develop, folds, classes, "attention", config, extra)
    report["both_labs_cv"] = cv
    print(f"Both labs in training: CV QWK {cv['qwk_mean']:.3f} acc {cv['accuracy_mean']:.3f}")

    test = np.flatnonzero(bags.split == "test")
    ext = other(external, name)
    for tag, models in (("one_lab", single), ("both_labs", both)):
        report[tag] = {
            "test": score_bags(run, f"test_{tag}", models, bags, test, classes),
            "external": score_bags(run, f"external_{tag}", models, ext, np.arange(len(ext.label)), classes),
        }
    save_models(run / "best.pt", name, "attention", classes, both)
    (run / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("features", help="one feature vector per patch")
    p.add_argument("--patches", type=Path, required=True)
    p.add_argument("--encoder", choices=ENCODERS, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--view", choices=VIEWS, default="raw")
    p.add_argument("--copies", type=int, default=0, help="extra copies with random stain changes")
    p.add_argument("--device", default="auto")
    p = sub.add_parser("adapt", help="pick a stain view on a second lab, train on both, test on a third")
    p.add_argument("--patches", type=Path, required=True)
    p.add_argument("--second", type=Path, required=True)
    p.add_argument("--external", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--features", nargs="+", required=True, help="feature sets of --patches to compare")
    p.add_argument("--device", default="auto")
    p = sub.add_parser("train", help="cross-validate, pick a variant, test it once")
    p.add_argument("--patches", type=Path, required=True)
    p.add_argument("--external", type=Path)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=MilConfig.epochs)
    p.add_argument("--repeats", type=int, default=MilConfig.repeats)
    p.add_argument("--device", default="auto")
    for name in ("adapt", "train"):
        sub.choices[name].add_argument("--max-foreign", type=float, help="drop patches with more non-H-DAB pixels")
    p = sub.add_parser("ink", help="share of non-H-DAB colours (margin inks) in every patch")
    p.add_argument("--reference", type=Path, nargs="+", required=True)
    p.add_argument("--apply", type=Path, nargs="*", default=[])
    p.add_argument("--device", default="auto")
    p = sub.add_parser("export", help="one file with everything the worker needs")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True, help="Phikon model.safetensors")
    p.add_argument("--colours", type=Path, required=True, help="features/normal_colours.npy written by `mil ink`")
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "features":
        out = extract(args.patches, args.encoder, args.weights, args.device, args.batch_size, args.num_workers,
                      args.view, args.copies)
        print(f"Written to {out}")
    elif args.command == "export":
        export_bundle(args.run, args.weights, args.colours, args.out)
        print(f"Written to {args.out}")
    elif args.command == "ink":
        for name, foreign in find_ink(args.reference, args.apply, device=args.device).items():
            print(f"{name:<20} {(foreign > 0.02).mean():.2%} of patches have over 2 % foreign pixels")
    elif args.command == "adapt":
        adapt(args.patches, args.second, args.external, args.run, MilConfig(), tuple(args.features), device=args.device,
              max_foreign=args.max_foreign)
        print(f"\nWritten to {args.run}")
    else:
        train_mil(args.patches, args.external, args.run, MilConfig(epochs=args.epochs, repeats=args.repeats),
                  device=args.device, max_foreign=args.max_foreign)
        print(f"\nWritten to {args.run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
