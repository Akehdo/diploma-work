import csv
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ml.prepare_tum import PATCH, TILE, cut, full_patches, prepare, split_slides, tiles_under


def test_patches_are_cut_from_the_joined_tiles() -> None:
    n = 8
    whole = np.random.default_rng(0).integers(0, 256, (n * TILE, n * TILE, 3), np.uint8)
    images = {(r, c): whole[r * TILE : (r + 1) * TILE, c * TILE : (c + 1) * TILE] for r in range(n) for c in range(n)}
    places = full_patches(set(images))
    assert len(places) == (n * TILE // PATCH) ** 2 == 49
    for r, c in places:
        assert np.array_equal(cut(r, c, images), whole[r * PATCH : (r + 1) * PATCH, c * PATCH : (c + 1) * PATCH])
    del images[3, 3]
    left = full_patches(set(images))
    assert 0 < len(left) < 49 and all((3, 3) not in tiles_under(*p) for p in left)


def test_split_is_half_of_every_score() -> None:
    scores = {f"{i:08x}": ("0", "1+", "2+", "3+")[i % 4] for i in range(200)}
    split = split_slides(scores, 0.5, 42)
    assert split == split_slides(dict(reversed(scores.items())), 0.5, 42)
    for c in ("0", "1+", "2+", "3+"):
        assert sum(split[s] == "test" for s in scores if scores[s] == c) == 25


def test_prepare(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    (tmp_path / "tum" / "data").mkdir(parents=True)
    ids = {f"a{i}": ("0", "1+", "2+", "3+")[i // 2] for i in range(8)}
    with (tmp_path / "tum" / "slides.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["slide_id", "her2_score", "tile_pairs"], *[[s, v, 16] for s, v in ids.items()]])
    for s, score in ids.items():
        rows = []
        for scan, grey in (("scan1", 60), ("scan2", 180)):
            for k in range(16):
                buf = io.BytesIO()
                Image.new("RGB", (TILE, TILE), (grey,) * 3).save(buf, "JPEG")
                rows.append({"scan": scan, "grid_row": k // 4, "grid_col": k % 4, "her2_score": score,
                             "image": {"bytes": buf.getvalue(), "path": None}})
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / "tum" / "data" / f"{s}.parquet")
    stats = prepare(tmp_path / "tum", tmp_path / "out", 1, limit=5)
    assert stats["slides"] == {"train": 4, "test": 4} and stats["patches"] == 40
    manifests = {}
    for tag, grey in (("gt450", 60), ("at2", 180)):
        root = tmp_path / f"out_{tag}_patches"
        with (root / "manifest.csv").open(encoding="utf-8") as f:
            manifests[tag] = list(csv.DictReader(f))
        image = np.asarray(Image.open(root / manifests[tag][0]["path"]))
        assert image.shape == (PATCH, PATCH, 3) and abs(int(image.mean()) - grey) < 3
    assert manifests["gt450"] == manifests["at2"]
