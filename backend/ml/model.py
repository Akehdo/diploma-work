"""HER2 patch classifier: torchvision backbone + 4-class head, and its checkpoint format.

A checkpoint carries everything inference needs: weights, class names, input
normalisation and the patch size / mpp the model was trained on.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torchvision import models

from ml.her2match import SCORES

BACKBONES = ("resnet18", "resnet34", "resnet50", "efficientnet_b0", "convnext_tiny")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CHECKPOINT_FORMAT = 1


def build_model(backbone: str, num_classes: int = len(SCORES), pretrained: bool = True) -> nn.Module:
    """ImageNet weights are downloaded once into $TORCH_HOME (mount it as a volume)."""
    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone {backbone!r}; choose one of {BACKBONES}")
    weights = "DEFAULT" if pretrained else None
    model = getattr(models, backbone)(weights=weights)
    if backbone.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif backbone.startswith("efficientnet"):
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    else:  # convnext
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


class Normalize(nn.Module):
    """uint8 NCHW batch on the device -> normalised float batch."""

    def __init__(self, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1) * 255)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() - self.mean) / self.std


def to_tensor_batch(batch: np.ndarray) -> torch.Tensor:
    """(n, h, w, 3) uint8 array from app.patches.iter_batches -> uint8 NCHW tensor."""
    return torch.from_numpy(np.ascontiguousarray(batch)).permute(0, 3, 1, 2)


def resolve_device(name: str) -> torch.device:
    """'cuda' fails loudly without a GPU; 'auto' falls back to CPU."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Check `nvidia-smi`, the NVIDIA driver and, in Docker, "
            "the NVIDIA Container Toolkit (`docker run --gpus all ...`). "
            "Set device = \"cpu\" or \"auto\" in the config to run without a GPU."
        )
    return torch.device(name)


def save_checkpoint(path: Path, model: nn.Module, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"format": CHECKPOINT_FORMAT, "state_dict": state, **meta}, path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    """Model in eval mode on `device`, plus the checkpoint metadata."""
    data = torch.load(path, map_location="cpu", weights_only=False)
    if data.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a HER2 checkpoint of format {CHECKPOINT_FORMAT}")
    model = build_model(data["backbone"], len(data["classes"]), pretrained=False)
    model.load_state_dict(data["state_dict"])
    model.to(device).eval()
    meta = {k: v for k, v in data.items() if k != "state_dict"}
    return model, meta
