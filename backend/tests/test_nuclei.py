"""Nucleus detector: BCData preparation, targets, peaks, matching, a short training run on CPU."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

torch = pytest.importorskip("torch")
h5py = pytest.importorskip("h5py")

from ml.nuclei import (  # noqa: E402
    NucleiConfig, find_peaks, focal_loss, heatmaps, load_checkpoint, match, score_images, train,
)
from ml.prepare_bcdata import Config, DatasetError, prepare  # noqa: E402


def h5(points: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as f:
        f.create_dataset("coordinates", data=points.astype(np.int64))
    return buffer.getvalue()


def bcdata_zip(path: Path, per_split: int = 4, size: int = 128) -> Path:
    """Fake BCData: brown (positive) and blue (negative) discs on white at the annotated points."""
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(path, "w") as z:
        for split in ("train", "validation", "test"):
            for n in range(per_split):
                image = Image.new("RGB", (size, size), (235, 230, 225))
                draw = ImageDraw.Draw(image)
                pts = {}
                for cls, colour in (("positive", (110, 60, 30)), ("negative", (90, 110, 170))):
                    p = rng.integers(10, size - 10, (6, 2))
                    pts[cls] = p
                    for x, y in p:
                        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=colour)
                buffer = io.BytesIO()
                image.save(buffer, "PNG")
                z.writestr(f"BCData/images/{split}/{n}.png", buffer.getvalue())
                for cls, p in pts.items():
                    z.writestr(f"BCData/annotations/{split}/{cls}/{n}.h5", h5(p))
    return path


def test_prepare_bcdata(tmp_path: Path) -> None:
    config = Config(source=bcdata_zip(tmp_path / "BCData.zip"), source_mpp=0.25, target_mpp=0.5, output_dir=tmp_path / "out")
    stats = prepare(config)
    assert stats["train"] == {"images": 4, "positive": 24, "negative": 24} and stats["val"]["images"] == 4
    with (config.output_dir / "manifest.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert Image.open(config.output_dir / rows[0]["path"]).size == (64, 64)
    assert float(rows[0]["ki67_index"]) == 0.5
    with (config.output_dir / "points.csv").open(encoding="utf-8") as f:
        pts = list(csv.DictReader(f))
    assert len(pts) == 12 * 12 and max(float(p["x"]) for p in pts) < 64
    assert json.loads((config.output_dir / "config.json").read_text(encoding="utf-8"))["classes"] == ["negative", "positive"]
    with pytest.raises(FileExistsError):
        prepare(config)
    with pytest.raises(DatasetError, match="not found"):
        prepare(Config(source=tmp_path / "nope.zip", output_dir=tmp_path / "o2"))


def test_heatmaps_peaks_and_matching() -> None:
    pts = np.array([[10.2, 12.0], [40.0, 30.0], [41.0, 50.0]])
    cls = np.array([0, 1, 1])
    maps = heatmaps(pts, cls, (64, 64), 2, sigma=2.0)
    assert maps.shape == (2, 64, 64) and maps[0, 12, 10] == 1.0 and maps[1, 30, 40] == 1.0
    found = find_peaks(torch.from_numpy(maps)[None], threshold=0.5, min_distance=3)[0]
    xy, c, _ = found
    assert sorted(map(tuple, xy.tolist())) == [(10.0, 12.0), (40.0, 30.0), (41.0, 50.0)]
    assert sorted(c.tolist()) == [0, 1, 1]
    # Perfect logits give a low loss, inverted ones a high loss.
    target = torch.from_numpy(maps)[None]
    good = torch.logit(target.clamp(1e-3, 1 - 1e-3))
    assert focal_loss(good, target) < focal_loss(-good, target)

    assert match(np.array([[0, 0], [10, 0]]), np.array([[1, 0], [30, 0]]), radius=3) == 1
    assert match(np.zeros((0, 2)), np.array([[1, 0]]), radius=3) == 0
    images = [{"pred_xy": np.array([[0, 0], [10, 0], [50, 50]]), "pred_cls": np.array([1, 0, 0]),
               "true_xy": np.array([[1, 0], [10, 1]]), "true_cls": np.array([1, 0])}]
    m = score_images(images, ["negative", "positive"], radius=3)
    assert m["per_class"]["positive"]["f1"] == 1.0
    assert m["per_class"]["negative"]["precision"] == 0.5 and m["per_class"]["negative"]["recall"] == 1.0
    assert m["index_mae"] == pytest.approx(abs(1 / 3 - 1 / 2))


def test_train_nuclei_on_cpu(tmp_path: Path) -> None:
    data = tmp_path / "data"
    prepare(Config(source=bcdata_zip(tmp_path / "BCData.zip", size=256), source_mpp=0.25, target_mpp=0.5, output_dir=data))
    config = NucleiConfig(data_dir=data, encoder="resnet18", pretrained=False, epochs=2, batch_size=2, crop=64,
                          device="cpu", amp=False, num_workers=0, early_stopping=0, runs_dir=tmp_path / "runs",
                          run_name="smoke", stain_augment=0.05)
    run = train(config)
    for name in ("best.pt", "last.pt", "config.json", "history.json", "metrics.json", "images_test.csv", "train.log"):
        assert (run / name).exists(), name
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert {"val", "test", "threshold"} <= set(metrics) and 0.1 <= metrics["threshold"] <= 0.7
    model, meta = load_checkpoint(run / "best.pt")
    assert meta["classes"] == ["negative", "positive"] and meta["target_mpp"] == 0.5 and meta["threshold"] == metrics["threshold"]
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 64, 96)).shape == (1, 2, 64, 96)


def test_lab_shift_changes_the_look_but_not_the_order_of_stains() -> None:
    from ml.nuclei import lab_shift

    white, blue, brown = (245, 245, 245), (130, 130, 190), (110, 60, 30)
    image = torch.zeros(1, 3, 32, 96)
    for k, color in enumerate((white, blue, brown)):
        image[0, :, :, 32 * k : 32 * k + 32] = torch.tensor(color).view(3, 1, 1)
    batch = image.repeat(16, 1, 1, 1)
    out = lab_shift(batch, torch.Generator().manual_seed(0))
    assert out.shape == batch.shape and out.min() >= 0 and out.max() <= 255
    means = out[:, :, 16].reshape(16, 3, 3, 32)[..., 10:22].mean(-1)  # image, channel, colour
    assert means[:, :, 0].std(0).max() > 5  # every image gets its own white point
    assert (means[:, 2, 2] < means[:, 2, 0]).all() and (means[:, 0, 1] < means[:, 0, 0]).all()
    assert torch.equal(out, lab_shift(batch, torch.Generator().manual_seed(0)))
