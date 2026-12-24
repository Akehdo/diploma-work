"""ADEL preparation: labels, slide split, tissue patches from tar archives, merging with another dataset."""

from __future__ import annotations

import csv
import io
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ml.merge_patches import merge
from ml.prepare_adel import Config, DatasetError, main, prepare, read_labels, split_slides

SCORES = ("0", "1+", "2+", "3+")


def jpeg(seed: int, size: tuple[int, int] = (512, 512), tissue: bool = True) -> bytes:
    """Light grey glass, with a stained left half when `tissue`."""
    pixels = np.full((size[1], size[0], 3), 242, dtype=np.uint8)
    if tissue:
        rng = np.random.default_rng(seed)
        pixels[:, : size[0] // 2] = rng.integers(60, 160, (size[1], size[0] // 2, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "JPEG", quality=95)
    return buffer.getvalue()


def labels_zip(path: Path, scores: dict[int, int]) -> Path:
    text = "fname,HER2score\n" + "".join(f"HER2_{s:03d}.png,{v}\n" for s, v in scores.items())
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("her2_dataset/labels.csv", "\ufeff" + text)
        z.writestr("her2_dataset/images/HER2_001.png", b"thumbnail")
    return path


def tar(path: Path, slides: list[int], gz: bool = False) -> Path:
    with tarfile.open(path, "w:gz" if gz else "w") as archive:
        for slide in slides:
            for tile, tissue in ((1, False), (2, True), (3, True)):
                data = jpeg(slide * 10 + tile, tissue=tissue)
                info = tarfile.TarInfo(f"data/HER2_{slide:03d}/HER2_{slide:03d}_{tile:05d}.jpg")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
    return path


@pytest.fixture
def adel(tmp_path: Path) -> Config:
    # 5 slides per score, so every split gets every score.
    scores = {s: (s - 1) // 5 for s in range(1, 21)}
    archives = tmp_path / "archives"
    archives.mkdir()
    tar(archives / "HER2_001_010.tar.gz", list(range(1, 11)))  # plain tar despite the name, as on HF
    tar(archives / "HER2_011_020.tar.gz", list(range(11, 21)), gz=True)
    # 512 px at 0.25 um/px -> 256 px at 0.5 -> 4 patches of 128 px, 2 of them tissue.
    return Config(labels=labels_zip(tmp_path / "her2_dataset.zip", scores), source=archives,
                  patch_size=128, max_per_slide=3, output_dir=tmp_path / "out")


def manifest(out: Path) -> list[dict]:
    with (out / "manifest.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_labels_and_split(adel: Config, tmp_path: Path) -> None:
    labels = read_labels(adel.labels)
    assert len(labels) == 20 and labels[1] == "0" and labels[20] == "3+"
    split = split_slides(labels, adel.fractions, 42)
    for score in SCORES:
        assert {split[s] for s, v in labels.items() if v == score} == {"train", "val", "test"}
    assert split == split_slides(labels, adel.fractions, 42)
    assert split != split_slides(labels, adel.fractions, 7)

    bad = tmp_path / "labels.csv"
    bad.write_text("fname,HER2score\nHER2_001.png,4\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="unexpected row"):
        read_labels(bad)


def test_prepare_from_archives(adel: Config) -> None:
    stats = prepare(adel)
    rows = manifest(adel.output_dir)
    # 2 tissue tiles x 2 tissue patches = 4 per slide, capped at 3; background tiles give none.
    assert len(rows) == 20 * 3 and stats["tiles"] == 60
    assert stats["labelled_slides_missing"] == [] and stats["slides_without_tissue"] == []
    for r in rows:
        image = Image.open(adel.output_dir / r["path"])
        assert image.size == (128, 128)
        assert np.asarray(image).mean() < 200  # tissue, not glass
    by_slide = {}
    for r in rows:
        by_slide.setdefault(r["slide_id"], set()).add(r["split"])
    assert all(len(s) == 1 for s in by_slide.values())
    config = json.loads((adel.output_dir / "config.json").read_text(encoding="utf-8"))
    assert config["patch"] == {"patch_size": 128, "target_mpp": 0.5}

    with pytest.raises(FileExistsError):
        prepare(adel)
    # Same patches from unpacked folders and with several workers.
    first = sorted((r["path"], r["split"]) for r in rows)
    prepare(adel, overwrite=True, workers=2)
    assert sorted((r["path"], r["split"]) for r in manifest(adel.output_dir)) == first


def test_missing_archives_are_reported(adel: Config, tmp_path: Path) -> None:
    (adel.source / "HER2_011_020.tar.gz").unlink()
    stats = prepare(adel)
    assert stats["labelled_slides_missing"] == list(range(11, 21))
    empty = tmp_path / "empty"
    empty.mkdir()
    adel.source, adel.output_dir = empty, tmp_path / "out2"
    with pytest.raises(DatasetError, match="no HER2"):
        prepare(adel)


def test_merge_keeps_main_splits(adel: Config, tmp_path: Path) -> None:
    prepare(adel)
    extra = tmp_path / "nabi"
    (extra / "patches").mkdir(parents=True)
    rows = [{"path": f"patches/{i}.jpg", "slide_id": "", "split": s, "score": "0", "label": 0, "source": str(i)}
            for i, s in enumerate(["train", "val", "test"])]
    for r in rows:
        Image.new("RGB", (128, 128)).save(extra / r["path"])
    with (extra / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (extra / "config.json").write_text(json.dumps({"task": "her2", "classes": list(SCORES),
                                                   "patch": {"patch_size": 128, "target_mpp": 0.5}}))
    out = tmp_path / "merged"
    stats = merge(adel.output_dir, [extra], out)
    assert stats["train"]["nabi"] == 2 and "nabi" not in stats["val"] and "nabi" not in stats["test"]
    merged = manifest(out)
    assert all((out / r["path"]).exists() for r in merged)

    from ml.train import read_manifest
    assert {r["split"] for r in read_manifest(out) if r["slide_id"] is None} == {"train"}

    (extra / "config.json").write_text(json.dumps({"classes": list(SCORES), "patch": {"patch_size": 64}}))
    with pytest.raises(ValueError, match="patch spec"):
        merge(adel.output_dir, [extra], tmp_path / "bad")


def test_cli(adel: Config, tmp_path: Path) -> None:
    config = tmp_path / "adel.toml"
    config.write_text(f"""
[dataset]
labels = "{adel.labels.as_posix()}"
source = "{adel.source.as_posix()}"
[patches]
patch_size = 128
max_per_slide = 2
[output]
dir = "{(tmp_path / 'cli').as_posix()}"
""", encoding="utf-8")
    assert main(["--config", str(config), "--workers", "1"]) == 0
    assert len(manifest(tmp_path / "cli")) == 40
