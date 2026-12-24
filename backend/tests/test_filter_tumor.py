import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from ml.filter_tumor import filter_tumor  # noqa: E402
from ml.merge_patches import merge  # noqa: E402
from ml.model import IMAGENET_MEAN, IMAGENET_STD, build_model, save_checkpoint  # noqa: E402
from ml.train import read_manifest  # noqa: E402

CLASSES = ["0", "1+", "2+", "3+"]


def make_patches(root: Path, slides: dict[int, tuple[str, int]], size: int = 32) -> Path:
    """slides: id -> (split, label); 6 patches per slide."""
    (root / "patches").mkdir(parents=True)
    rows = []
    rng = np.random.default_rng(0)
    for slide, (split, label) in slides.items():
        for k in range(6):
            path = f"patches/{slide}_{k}.jpg"
            Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)).save(root / path)
            rows.append({"path": path, "slide_id": slide, "split": split, "score": CLASSES[label], "label": label,
                         "source": f"s{slide}"})
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    config = {"task": "her2", "classes": CLASSES, "dataset": "fake", "patch": {"patch_size": size, "target_mpp": 0.5}}
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return root


def tumor_model(path: Path, winner: int, patch_size: int = 32) -> Path:
    model = build_model("resnet18", 2, pretrained=False)
    with torch.no_grad():
        model.fc.weight.zero_()
        model.fc.bias.zero_()
        model.fc.bias[winner] = 10.0
    meta = {"model_version": f"tumor-{winner}", "backbone": "resnet18", "classes": ["non_tumor", "tumor"],
            "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD}, "patch_size": patch_size,
            "target_mpp": 0.5, "epoch": 1}
    save_checkpoint(path, model, meta)
    return path


def test_filter_keeps_tumour_and_tops_up_slides(tmp_path: Path) -> None:
    src = make_patches(tmp_path / "adel", {1: ("train", 0), 2: ("val", 2), 3: ("test", 3)})
    opts = dict(device="cpu", num_workers=0, batch_size=4)

    stats = filter_tumor(src, tumor_model(tmp_path / "all.pt", 1), tmp_path / "all", **opts)
    assert stats["after"] == stats["before"] and stats["slides_topped_up"] == 0
    rows = read_manifest(tmp_path / "all")
    assert len(rows) == 18 and all((tmp_path / "all" / r["path"]).exists() for r in rows)
    assert float(rows[0]["tumor_prob"]) > 0.99
    config = json.loads((tmp_path / "all" / "config.json").read_text(encoding="utf-8"))
    assert config["patch"] == {"patch_size": 32, "target_mpp": 0.5} and config["tumor_filter"]["min_prob"] == 0.5

    # Nothing is tumour: every slide keeps its 2 most tumour-like patches and none drops out.
    stats = filter_tumor(src, tumor_model(tmp_path / "none.pt", 0), tmp_path / "none", min_per_slide=2, **opts)
    assert stats["slides_topped_up"] == 3
    assert {s: sum(c.values()) for s, c in stats["after"].items()} == {"train": 2, "val": 2, "test": 2}
    assert stats["after"]["test"]["3+"] == 2

    # The filtered set can be merged like any prepared dataset; paths still resolve.
    extra = make_patches(tmp_path / "nabi", {7: ("train", 1)})
    merge(tmp_path / "all", [extra], tmp_path / "merged")
    merged = read_manifest(tmp_path / "merged")
    assert len(merged) == 24 and all((tmp_path / "merged" / r["path"]).exists() for r in merged)


def test_filter_rejects_other_patch_size(tmp_path: Path) -> None:
    src = make_patches(tmp_path / "adel", {1: ("train", 0)})
    with pytest.raises(ValueError, match="expects patches"):
        filter_tumor(src, tumor_model(tmp_path / "t.pt", 1, patch_size=64), tmp_path / "out", device="cpu",
                     num_workers=0)
