"""HER2-IHC-40x preparation, training without slide ids, external slide scoring."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.patches import PatchSpec
from ml.prepare_nabi import Config, DatasetError, Tile, main, prepare, validation_names

SCORES = ("0", "1+", "2+", "3+")


def png(seed: int, size: int = 128) -> bytes:
    pixels = np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "PNG")
    return buffer.getvalue()


def files(split: str, per_score: int, seed: int) -> dict[str, bytes]:
    return {
        f"class_{s}/her2-{s}-score_{split}_{i:02d}.png": png(seed + 100 * k + i)
        for k, s in enumerate(SCORES)
        for i in range(1, per_score + 1)
    }


def zipped(content: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in content.items():
            z.writestr(name, data)
    return buffer.getvalue()


def write_archive(path: Path, folder: str = "WSI-based-dataset", kind: str = "wsi",
                  extra: dict[str, bytes] | None = None) -> Path:
    path.write_bytes(zipped({
        f"{folder}/train_data_{kind}.zip": zipped({**files("train", 10, 0), **(extra or {})}),
        f"{folder}/test_data_{kind}.zip": zipped(files("test", 3, 1000)),
    }))
    return path


def config(source: Path, out: Path) -> Config:
    # 128 px at 0.125 um/px -> 32 px at 0.5 um/px.
    return Config(source=source, val_fraction=0.2, patch_size=32, output_dir=out)


def manifest(out: Path) -> list[dict]:
    with (out / "manifest.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_prepares_nested_archive(tmp_path: Path) -> None:
    source = write_archive(tmp_path / "wsi.zip")
    stats = prepare(config(source, tmp_path / "out"))
    rows = manifest(tmp_path / "out")
    assert {s: v["patches"] for s, v in stats["splits"].items()} == {"train": 32, "val": 8, "test": 12}
    assert all(set(v["patches_per_score"].values()) == {n} for v, n in
               zip((stats["splits"][s] for s in ("train", "val", "test")), (8, 2, 3)))
    # The authors' test split stays test, and only it.
    assert all((r["split"] == "test") == ("_test_" in r["source"]) for r in rows)
    assert all(SCORES[int(r["label"])] == r["score"] and r["slide_id"] == "" for r in rows)
    with Image.open(tmp_path / "out" / rows[0]["path"]) as image:
        assert image.size == (32, 32)
    meta = json.loads((tmp_path / "out" / "config.json").read_text(encoding="utf-8"))
    assert meta["patch"] == {"patch_size": 32, "target_mpp": 0.5}
    assert stats["identical_tiles_in_train_and_test"] == 0

    with pytest.raises(FileExistsError):
        prepare(config(source, tmp_path / "out"))


def test_unpacked_folder_gives_the_same_split(tmp_path: Path) -> None:
    source = write_archive(tmp_path / "wsi.zip")
    prepare(config(source, tmp_path / "a"))
    for name, data in {**files("train", 10, 0), **files("test", 3, 1000)}.items():
        target = tmp_path / "unpacked" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    prepare(config(tmp_path / "unpacked", tmp_path / "b"))
    assert manifest(tmp_path / "a") == manifest(tmp_path / "b")


def test_rejects_patch_level_split(tmp_path: Path) -> None:
    by_name = write_archive(tmp_path / "p.zip", folder="Patch-based-dataset", kind="patch")
    with pytest.raises(DatasetError, match="patch-level split"):
        prepare(config(by_name, tmp_path / "out"))

    unpacked = tmp_path / "Patch-based-dataset" / "class_0"
    unpacked.mkdir(parents=True)
    (unpacked / "her2-0-score_train_01.png").write_bytes(png(1))
    with pytest.raises(DatasetError, match="patch-level split"):
        prepare(config(unpacked.parent, tmp_path / "out"))

    # Renamed archive: many tiles whose name disagrees with their folder.
    renamed = write_archive(tmp_path / "r.zip", extra={"class_1+/her2-0-score_train_77.png": png(5)})
    with pytest.raises(DatasetError, match="name and folder"):
        prepare(config(renamed, tmp_path / "out"))
    assert not (tmp_path / "out").exists()
    assert main(["--source", str(renamed)]) == 1


def test_rejects_wrong_scale(tmp_path: Path) -> None:
    cfg = config(write_archive(tmp_path / "wsi.zip"), tmp_path / "out")
    cfg.source_mpp = 0.25
    with pytest.raises(DatasetError, match="expected 64x64"):
        prepare(cfg)
    assert not (tmp_path / "out" / "manifest.csv").exists()


def test_validation_is_contiguous_and_seeded() -> None:
    tiles = [Tile(f"{s}_{i}", s, "train", i, bytes) for s in SCORES for i in range(40)]
    names = validation_names(tiles, 0.25, seed=1)
    assert names == validation_names(list(reversed(tiles)), 0.25, seed=1)
    for s in SCORES:
        numbers = sorted(int(n.split("_")[1]) for n in names if n.startswith(f"{s}_"))
        assert numbers == list(range(numbers[0], numbers[0] + 10))


def test_train_without_slide_ids_then_external(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from ml.external import evaluate_external
    from ml.mock_dataset import make_dataset
    from ml.model import build_model, save_checkpoint
    from ml.prepare_dataset import Config as SlideConfig, prepare as prepare_slides
    from ml.train import TrainConfig, train

    prepare(config(write_archive(tmp_path / "wsi.zip"), tmp_path / "nabi"))
    options = dict(patches_dir=tmp_path / "nabi", backbone="resnet18", pretrained=False, epochs=1, batch_size=8,
                   device="cpu", num_workers=0, runs_dir=tmp_path / "runs")
    with pytest.raises(ValueError, match="slide ids"):
        train(TrainConfig(**options, run_name="bad", select_metric="slide_qwk"))
    assert not (tmp_path / "runs" / "bad").exists()
    run = train(TrainConfig(**options, run_name="nabi"))
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["test"]["patch"]["n"] == 12 and metrics["test"]["slide"] is None
    assert not (run / "slides_test.csv").exists()

    make_dataset(tmp_path / "slides", slides_per_score=2, width=1024, height=768, seed=2)

    def slides(out: Path, size: int) -> Path:
        prepare_slides(SlideConfig(root=tmp_path / "slides", slide_path="raw/IHC/{id:03d}.tif", max_per_slide=5,
                                   split_mode="stratified", output_dir=out,
                                   patch=PatchSpec(patch_size=size, target_mpp=0.5, min_tissue_fraction=0.5)))
        return out

    external = slides(tmp_path / "ext", 32)
    # A tumour model that calls every patch non-tumour: the score falls back to all tissue.
    model = build_model("resnet18", 2, pretrained=False)
    with torch.no_grad():
        model.fc.weight.zero_()
        model.fc.bias.copy_(torch.tensor([5.0, -5.0]))
    meta = {"model_version": "t", "backbone": "resnet18", "classes": ["non_tumor", "tumor"], "patch_size": 32, "target_mpp": 0.5,
            "normalization": {"mean": (0.5,) * 3, "std": (0.2,) * 3}, "epoch": 0}
    save_checkpoint(tmp_path / "tumor.pt", model, meta)

    plain = evaluate_external(run, external, device="cpu", num_workers=0)
    assert plain["slide"]["n"] == 8 and {s["basis"] for s in plain["slides"]} == {"all"}
    report = evaluate_external(run, external, tmp_path / "tumor.pt", device="cpu", num_workers=0)
    assert {s["basis"] for s in report["slides"]} == {"no_tumor"}
    assert (run / "external_ext.csv").exists()
    # The run's own metrics are left alone.
    assert json.loads((run / "metrics.json").read_text(encoding="utf-8")) == metrics

    with pytest.raises(ValueError, match="expects patches"):
        evaluate_external(run, slides(tmp_path / "ext64", 64), device="cpu", num_workers=0)
    with pytest.raises(ValueError, match="slide ids"):
        evaluate_external(run, tmp_path / "nabi", device="cpu", num_workers=0)
