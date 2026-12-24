from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from app.patches import PatchSpec
from ml.her2match import (
    MetadataError,
    load_slides,
    normalize_score,
    read_scores,
    stratified_splits,
)
from ml.mock_dataset import make_dataset
from ml.prepare_dataset import Config, prepare


@pytest.fixture(scope="module")
def mock_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("her2match")
    make_dataset(root, slides_per_score=3, width=2048, height=1536, seed=1)
    return root


def make_config(root: Path, out: Path, **overrides) -> Config:
    config = Config(
        root=root,
        slide_path="raw/IHC/{id:03d}.tif",
        patch=PatchSpec(patch_size=128, target_mpp=0.5, min_tissue_fraction=0.5),
        max_per_slide=20,
        output_dir=out,
    )
    return replace(config, **overrides)


def read_manifest(out: Path) -> list[dict]:
    with (out / "manifest.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_reads_zenodo_csv_format(tmp_path: Path) -> None:
    path = tmp_path / "scores.csv"
    path.write_text("slide ID;HER score;set\n1;0;test\n2;1+;validation\n5;3+;training\n\n", encoding="utf-8-sig")
    assert read_scores(path) == [(1, "0", "test"), (2, "1+", "val"), (5, "3+", "train")]

    assert normalize_score(" 2 ") == "2+"
    with pytest.raises(MetadataError):
        normalize_score("4+")

    path.write_text("slide ID;HER score;set\n1;0;test\n1;2+;test\n", encoding="utf-8-sig")
    with pytest.raises(MetadataError, match="twice"):
        read_scores(path)


def test_missing_slide_files_are_reported(mock_root: Path) -> None:
    with pytest.raises(MetadataError, match="missing"):
        load_slides(mock_root, "HER2match_scores.csv", "raw/IHC/{id:03d}.mrxs")


def test_stratified_splits_are_reproducible_and_disjoint() -> None:
    rows = [(i, ("0", "1+", "2+", "3+")[i % 4]) for i in range(1, 41)]
    fractions = {"train": 0.6, "val": 0.15, "test": 0.25}
    a = stratified_splits(rows, fractions, seed=7)
    assert a == stratified_splits(rows, fractions, seed=7)
    assert a != stratified_splits(rows, fractions, seed=8)
    assert set(a) == {i for i, _ in rows}  # every slide in exactly one split
    # 10 slides per score -> 6 / 1.5 / 2.5, rounded to 6 / 2 / 2 or 6 / 1 / 3.
    for score in ("0", "1+", "2+", "3+"):
        ids = [i for i, s in rows if s == score]
        assert sum(a[i] == "train" for i in ids) == 6


def test_prepare_writes_manifest_stats_and_patches(mock_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    config = make_config(mock_root, out, splits_file=tmp_path / "repo" / "splits.csv")
    stats = prepare(config)

    rows = read_manifest(out)
    assert rows, "no patches were extracted"
    # Splits come from the CSV and never share a slide.
    slides_by_split = {s: {r["slide_id"] for r in rows if r["split"] == s} for s in ("train", "val", "test")}
    assert not (slides_by_split["train"] & slides_by_split["val"])
    assert not (slides_by_split["train"] & slides_by_split["test"])
    assert not (slides_by_split["val"] & slides_by_split["test"])
    assert {s: v["slides"] for s, v in stats["splits"].items()} == {"train": 4, "val": 4, "test": 4}

    # Weak labels: every patch carries its slide's score.
    scores = {str(i): s for i, s, _ in read_scores(mock_root / "HER2match_scores.csv")}
    assert all(r["score"] == scores[r["slide_id"]] for r in rows)
    assert {r["label"] for r in rows} == {"0", "1", "2", "3"}

    # Patches exist, have the right size and the actual mpp is recorded.
    first = rows[0]
    with Image.open(out / first["path"]) as image:
        assert image.size == (128, 128)
    assert float(first["mpp_x"]) == pytest.approx(0.5)
    assert all(float(r["tissue_fraction"]) >= 0.5 for r in rows)
    per_slide = {}
    for r in rows:
        per_slide[r["slide_id"]] = per_slide.get(r["slide_id"], 0) + 1
    assert max(per_slide.values()) <= 20

    assert sum(v["patches"] for v in stats["splits"].values()) == len(rows)
    assert json.loads((out / "stats.json").read_text(encoding="utf-8")) == stats
    assert (tmp_path / "repo" / "splits.csv").read_text() == (out / "splits.csv").read_text()


def test_rerun_gives_identical_output(mock_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    config = make_config(mock_root, out)
    prepare(config)
    first = (out / "manifest.csv").read_bytes()
    first_files = sorted(p.relative_to(out).as_posix() for p in (out / "patches").rglob("*.jpg"))

    with pytest.raises(FileExistsError):
        prepare(config)
    prepare(config, overwrite=True, workers=2)
    assert (out / "manifest.csv").read_bytes() == first
    assert sorted(p.relative_to(out).as_posix() for p in (out / "patches").rglob("*.jpg")) == first_files

    # A different seed samples different patches from the same slides.
    other = tmp_path / "other"
    prepare(replace(config, seed=1, output_dir=other))
    assert (other / "manifest.csv").read_bytes() != first


def test_dry_run_writes_nothing(mock_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "dry"
    stats = prepare(make_config(mock_root, out), dry_run=True, limit=2)
    assert not out.exists()
    assert sum(v["slides"] for v in stats["splits"].values()) == 2


def test_config_file(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text(
        'seed = 3\n[dataset]\nroot = "data/x"\nsplit_mode = "stratified"\n'
        "fractions = { train = 0.8, test = 0.2 }\n"
        "[patches]\npatch_size = 224\ntarget_mpp = 1.0\nmax_per_slide = 0\nformat = \"png\"\n"
        '[output]\ndir = "data/y"\n',
        encoding="utf-8",
    )
    config = Config.load(path)
    assert config.seed == 3 and config.split_mode == "stratified"
    assert config.fractions == {"train": 0.8, "test": 0.2}
    assert config.patch.patch_size == 224 and config.patch.target_mpp == 1.0
    assert (config.max_per_slide, config.image_format) == (0, "png")
    assert config.root.parts[-2:] == ("data", "x")
    assert config.splits_file is None
