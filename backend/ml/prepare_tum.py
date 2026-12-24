"""Turn TUM-HER2-TwoScans (Munich, 2026) into two patch datasets for ``ml mil``.

    python -m ml prepare-tum --source ../tum --out ../data/tum --workers 32

Source: https://huggingface.co/datasets/SchuefflerLab/tum-her2-twoscans (gated, CC BY-NC-ND 4.0: request
access yourself, do not share the data or patches made from it). 200 slides, one per case, 50 per score
from routine reports, each scanned on an Aperio GT450 (scan1) and an Aperio AT2 (scan2).

The release has adjacent 224 px tiles at 0.5 um/px, the models here take 256 px patches at 0.5 um/px.
Resizing the tiles would change the size of the nuclei, so the tile grid is put together again and cut
into a 256 px grid; a patch is used when every tile under it was released. At most ``max_per_slide``
patches are kept, chosen by a seeded shuffle. Both scans give the same slides, places and splits:
``<out>_gt450_patches`` and ``<out>_at2_patches``.

Half of the slides of every score are the test split. The split depends only on the ids, the scores and
the seed, so it was fixed before any model saw the slides.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from ml.her2match import LABELS, SCORES

TILE, PATCH = 224, 256
SCANS = {"scan1": "gt450", "scan2": "at2"}
MANIFEST_FIELDS = ["path", "slide_id", "split", "score", "label", "source"]


def split_slides(scores: dict[str, str], test: float, seed: int) -> dict[str, str]:
    """Slide id -> "train" or "test", the same share of every score."""
    rng, out = random.Random(seed), {}
    for score in SCORES:
        ids = sorted(s for s, v in scores.items() if v == score)
        rng.shuffle(ids)
        n = round(len(ids) * test)
        out.update({s: "test" if i < n else "train" for i, s in enumerate(ids)})
    return out


def tiles_under(row: int, col: int) -> list[tuple[int, int]]:
    """Grid places of the tiles that a patch of the 256 px grid covers."""
    def span(i: int) -> range:
        return range(i * PATCH // TILE, (i * PATCH + PATCH - 1) // TILE + 1)
    return [(r, c) for r in span(row) for c in span(col)]


def full_patches(tiles: set[tuple[int, int]]) -> list[tuple[int, int]]:
    places = {(r * TILE // PATCH + a, c * TILE // PATCH + b) for r, c in tiles for a in (0, 1) for b in (0, 1)}
    return sorted(p for p in places if all(t in tiles for t in tiles_under(*p)))


def cut(row: int, col: int, images: dict[tuple[int, int], np.ndarray]) -> np.ndarray:
    under = tiles_under(row, col)
    r0, c0 = under[0]
    r1, c1 = under[-1]
    whole = np.concatenate([np.concatenate([images[r, c] for c in range(c0, c1 + 1)], 1) for r in range(r0, r1 + 1)])
    y, x = row * PATCH - r0 * TILE, col * PATCH - c0 * TILE
    return whole[y : y + PATCH, x : x + PATCH]


def cut_slide(job: tuple[Path, int, str, str, Path, int, int]) -> dict[str, list[dict]]:
    import pyarrow.parquet as pq

    path, number, score, split, out, limit, seed = job
    table = pq.read_table(path, columns=["scan", "grid_row", "grid_col", "image", "her2_score"])
    if set(table["her2_score"].to_pylist()) != {score}:
        raise ValueError(f"{path.name}: the score differs from slides.csv")
    scan = np.array(table["scan"].to_pylist())
    place = list(zip(table["grid_row"].to_pylist(), table["grid_col"].to_pylist()))
    jpeg = table["image"].combine_chunks().field("bytes")
    index = {s: {place[i]: int(i) for i in np.flatnonzero(scan == s)} for s in SCANS}
    chosen = full_patches(set(index["scan1"]) & set(index["scan2"]))
    random.Random(f"{seed}/{path.stem}").shuffle(chosen)
    rows = {}
    for s, tag in SCANS.items():
        root = Path(f"{out}_{tag}_patches")
        folder = f"patches/{split}/{LABELS[score]}"
        (root / folder).mkdir(parents=True, exist_ok=True)
        rows[tag] = []
        for r, c in sorted(chosen[:limit]):
            images = {t: np.asarray(Image.open(io.BytesIO(jpeg[index[s][t]].as_py())).convert("RGB"))
                      for t in tiles_under(r, c)}
            rel = f"{folder}/tum{number:03}_{c * PATCH}_{r * PATCH}.jpg"
            Image.fromarray(cut(r, c, images)).save(root / rel, quality=95, subsampling=0)
            rows[tag].append({"path": rel, "slide_id": number, "split": split, "score": score,
                              "label": LABELS[score], "source": path.stem})
    return rows


def prepare(source: Path, out: Path, workers: int, limit: int = 300, test: float = 0.5, seed: int = 42) -> dict:
    with (source / "slides.csv").open(encoding="utf-8") as f:
        scores = {r["slide_id"]: r["her2_score"] for r in csv.DictReader(f)}
    roots = {tag: Path(f"{out}_{tag}_patches") for tag in SCANS.values()}
    for root in roots.values():
        if root.exists():
            raise FileExistsError(f"{root} already exists")
    split = split_slides(scores, test, seed)
    jobs = [(source / "data" / f"{s}.parquet", i, scores[s], split[s], out, limit, seed)
            for i, s in enumerate(sorted(scores), 1)]
    missing = [j[0].name for j in jobs if not j[0].exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} slides are not downloaded: {missing[:3]}")
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(cut_slide, jobs))
    empty = [j[0].stem for j, p in zip(jobs, parts) if not p["gt450"]]
    if empty:
        raise ValueError(f"Slides without a single full patch: {empty}")
    counts = [len(p["gt450"]) for p in parts]
    stats = {
        "slides": {k: sum(v == k for v in split.values()) for k in ("train", "test")},
        "slides_per_score": {c: sum(v == c for v in scores.values()) for c in SCORES},
        "patches": sum(counts), "patches_per_slide": {"min": min(counts), "median": float(np.median(counts))},
    }
    for tag, root in roots.items():
        config = {
            "task": "her2", "classes": list(SCORES), "dataset": "hf:SchuefflerLab/tum-her2-twoscans", "scan": tag,
            "seed": seed, "max_per_slide": limit, "split_by_slide": {s: split[s] for s in sorted(split)},
            "patch": {"patch_size": PATCH, "target_mpp": 0.5},
        }
        (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        (root / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(r for p in parts for r in p[tag])
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="folder with slides.csv and data/*.parquet")
    parser.add_argument("--out", type=Path, required=True, help="prefix of the two output folders")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-per-slide", type=int, default=300)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.source, args.out, args.workers, args.max_per_slide), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
