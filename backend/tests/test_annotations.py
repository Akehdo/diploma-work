"""Tumour annotations: export from the API, patches for training, a CPU smoke run."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from ml.prepare_annotations import CLASSES, Config, prepare, split_slides
from app.patches import PatchSpec
from tests.conftest import write_pyramid_tiff


def rect(x0: int, y0: int, x1: int, y1: int) -> dict:
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


@pytest.fixture
def exported(client: TestClient, settings: Settings) -> dict:
    """Three library slides, each with one tumour and one non-tumour region, plus noise."""
    for i in range(3):
        write_pyramid_tiff(settings.library_dir / "IHC" / f"s{i}.tif", tissue=[(0, 0, 4096, 3072)])
        sid = client.post("/api/slides/import", json={"path": f"IHC/s{i}.tif"}).json()["id"]
        for label, geometry, review in (
            ("tumor", rect(256, 256, 1280, 1280), "draft"),
            ("non_tumor", rect(2048, 256, 3072, 1280), "verified"),
            ("analysis", rect(0, 0, 512, 512), "verified"),
        ):
            res = client.post(f"/api/slides/{sid}/rois", json={
                "kind": "rectangle", "geometry": geometry, "label": label, "review": review, "author": "claude",
            })
            assert res.status_code == 201, res.text
    return client.get("/api/annotations").json()


def test_export_lists_library_slides_and_annotations_only(client: TestClient, exported: dict) -> None:
    assert exported["format"] == 1
    assert [s["path"] for s in exported["slides"]] == ["IHC/s0.tif", "IHC/s1.tif", "IHC/s2.tif"]
    labels = {r["label"] for s in exported["slides"] for r in s["rois"]}
    assert labels == {"tumor", "non_tumor"}
    verified = client.get("/api/annotations", params={"include_drafts": False}).json()
    assert {r["label"] for s in verified["slides"] for r in s["rois"]} == {"non_tumor"}


def test_split_is_by_slide_and_seeded() -> None:
    paths = [f"IHC/{i:03d}.mrxs" for i in range(17)]
    split = split_slides(paths, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=42)
    assert split == split_slides(list(reversed(paths)), {"train": 0.6, "val": 0.2, "test": 0.2}, seed=42)
    counts = {s: list(split.values()).count(s) for s in ("train", "val", "test")}
    assert counts == {"train": 11, "val": 3, "test": 3}


def _prepare(exported: dict, settings: Settings, tmp_path: Path, include_drafts: bool = True) -> tuple[Config, dict]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "tumor.json"
    path.write_text(json.dumps(exported), encoding="utf-8")
    config = Config(
        annotations=path,
        root=settings.library_dir,
        include_drafts=include_drafts,
        patch=PatchSpec(patch_size=64, target_mpp=0.5, min_roi_fraction=0.75, min_tissue_fraction=0.5),
        max_per_roi=10,
        output_dir=tmp_path / "out",
    )
    return config, prepare(config)


def test_prepare_cuts_regions_into_labelled_patches(exported: dict, settings: Settings, tmp_path: Path) -> None:
    config, stats = _prepare(exported, settings, tmp_path)
    with (config.output_dir / "manifest.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # 2 regions x 3 slides, at most 10 patches each; every slide in exactly one split.
    assert len(rows) == 60
    assert {r["roi_label"] for r in rows} == set(CLASSES)
    assert all(CLASSES[int(r["label"])] == r["roi_label"] for r in rows)
    by_slide = {}
    for r in rows:
        by_slide.setdefault(r["slide"], set()).add(r["split"])
    assert all(len(s) == 1 for s in by_slide.values())
    assert {s for v in by_slide.values() for s in v} == {"train", "val", "test"}
    assert (config.output_dir / rows[0]["path"]).is_file()
    # Tumour patches lie inside the tumour rectangle (x < 1280 at level 0).
    assert all(int(r["x"]) < 1280 for r in rows if r["roi_label"] == "tumor")
    meta = json.loads((config.output_dir / "config.json").read_text(encoding="utf-8"))
    assert meta["task"] == "tumor" and meta["classes"] == list(CLASSES)
    assert meta["patch"]["target_mpp"] == 0.5

    _, verified = _prepare(exported, settings, tmp_path / "v", include_drafts=False)
    assert sum(s["per_class"]["tumor"] for s in verified["splits"].values()) == 0


def test_tumor_model_trains_on_cpu(exported: dict, settings: Settings, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from ml.model import load_checkpoint
    from ml.train import TrainConfig, train

    config, _ = _prepare(exported, settings, tmp_path)
    run_dir = train(TrainConfig(
        patches_dir=config.output_dir, backbone="resnet18", pretrained=False, epochs=1, batch_size=8,
        early_stopping=0, device="cpu", num_workers=0, runs_dir=tmp_path / "runs", run_name="tumor-smoke",
    ))
    model, meta = load_checkpoint(run_dir / "best.pt", "cpu")
    assert meta["task"] == "tumor" and meta["classes"] == list(CLASSES)
    assert meta["patch_size"] == 64 and meta["target_mpp"] == 0.5
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    # "Slide" metrics are per annotated region here: 2 regions in the test slide.
    assert metrics["test"]["slide"]["n"] == 2
