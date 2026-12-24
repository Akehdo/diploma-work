"""Turn the ADEL HER2 dataset (Kazakhstan, 2025) into a patch dataset for ``ml train``.

    python -m ml prepare-adel --config ml/configs/adel.toml --workers 16

Sources (CC BY 4.0):

* labels: ``her2_dataset.zip`` from https://zenodo.org/records/15872690
  (``her2_dataset/labels.csv``: ``fname,HER2score`` with 0..3 for 0, 1+, 2+, 3+;
  equivocal cases confirmed by ISH);
* tiles: ``data/HER2_<a>_<b>.tar.gz`` from
  https://huggingface.co/datasets/aidosSarsembayev/adel_dataset_1
  (despite the name, plain tar). Each slide ``HER2_<id>`` is cut into JPEG
  tiles of up to 10000 x 10000 px, background tiles included.

The scanner (KFB PRO 120, 40x) does not write its resolution into the tiles;
``source_mpp = 0.25`` is the usual value for 40x and matches the size of
nuclei and adipocytes on the tiles. A tile is shrunk by ``target_mpp /
source_mpp`` (2 by default, done by the JPEG decoder itself), cut into a grid
of ``patch_size`` patches, and patches with too little tissue are dropped.
At most ``max_per_slide`` patches are kept per slide, chosen by a seeded hash
of their position, so the result does not depend on the order of the archives.

Slides are split into train, val and test by slide, stratified by score.
The tar archives are read as streams; nothing is unpacked to disk.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import io
import json
import random
import re
import shutil
import sys
import tarfile
import tomllib
import zipfile
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from app.config import REPO_ROOT
from ml.her2match import LABELS, SCORES, SPLITS

# HER2_023/HER2_023_00007.jpg (possibly under data/).
TILE = re.compile(r"^HER2_(?P<slide>\d+)_(?P<tile>\d+)\.jpe?g$", re.I)
LABEL_NAME = re.compile(r"^HER2_(?P<slide>\d+)\.\w+$", re.I)
MANIFEST_FIELDS = ["path", "slide_id", "split", "score", "label", "source"]
# Tiles are 10000 px; a 40x slide of a few cm fits in far fewer pixels than this.
Image.MAX_IMAGE_PIXELS = 20000 * 20000


class DatasetError(ValueError):
    pass


@dataclass
class Config:
    # her2_dataset.zip from Zenodo, or the labels.csv inside it.
    labels: Path
    # Folder with the HER2_*.tar(.gz) archives and/or their unpacked HER2_<id>/ folders.
    source: Path
    seed: int = 42
    fractions: dict[str, float] = field(default_factory=lambda: {"train": 0.7, "val": 0.15, "test": 0.15})
    source_mpp: float = 0.25
    patch_size: int = 256
    target_mpp: float = 0.5
    # A pixel is tissue if the optical density of its darkest channel is above this.
    # ADEL glass is light grey (OD ~0.02, 99th percentile 0.03); pale tissue starts near 0.05.
    tissue_threshold: float = 0.05
    min_tissue_fraction: float = 0.5
    max_per_slide: int = 300
    jpeg_quality: int = 95
    output_dir: Path = REPO_ROOT / "data" / "adel_patches"

    @classmethod
    def load(cls, path: Path) -> Config:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        flat = {"seed": raw.get("seed", 42), **raw.get("dataset", {}), **raw.get("patches", {})}
        flat["jpeg_quality"] = flat.pop("quality", 95)
        flat["output_dir"] = raw.get("output", {}).get("dir", "data/adel_patches")
        for key in ("labels", "source", "output_dir"):
            p = Path(flat[key])
            flat[key] = p if p.is_absolute() else REPO_ROOT / p
        config = cls(**flat)
        config.validate()
        return config

    def validate(self) -> None:
        if set(self.fractions) != set(SPLITS) or abs(sum(self.fractions.values()) - 1) > 1e-6:
            raise ValueError(f"fractions must give {SPLITS} and sum to 1")
        if self.target_mpp < self.source_mpp:
            raise ValueError("target_mpp must not be finer than source_mpp")
        if not 0 < self.min_tissue_fraction <= 1 or self.max_per_slide <= 0:
            raise ValueError("min_tissue_fraction must be in (0, 1] and max_per_slide positive")

    @property
    def scale(self) -> float:
        return self.target_mpp / self.source_mpp


# ---------------------------------------------------------------------------
# Labels and split


def read_labels(path: Path) -> dict[int, str]:
    """Slide id -> HER2 score from labels.csv or the Zenodo zip that holds it."""
    if not path.exists():
        raise DatasetError(f"{path} not found; download her2_dataset.zip from https://zenodo.org/records/15872690")
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if PurePosixPath(n).name.lower() == "labels.csv"]
            if not names:
                raise DatasetError(f"{path}: no labels.csv inside")
            text = z.read(names[0]).decode("utf-8-sig")
    else:
        text = path.read_text(encoding="utf-8-sig")
    labels: dict[int, str] = {}
    for row in csv.DictReader(io.StringIO(text)):
        match = LABEL_NAME.match((row.get("fname") or "").strip())
        value = (row.get("HER2score") or "").strip()
        if not match or value not in ("0", "1", "2", "3"):
            raise DatasetError(f"{path}: unexpected row {row}")
        slide = int(match["slide"])
        if slide in labels:
            raise DatasetError(f"{path}: slide {slide} is listed twice")
        labels[slide] = SCORES[int(value)]
    if not labels:
        raise DatasetError(f"{path}: no labels")
    return labels


def split_slides(labels: dict[int, str], fractions: dict[str, float], seed: int) -> dict[int, str]:
    """Seeded split by slide, stratified by score; every split gets each score that has 3+ slides."""
    split: dict[int, str] = {}
    for score in SCORES:
        slides = sorted(s for s, v in labels.items() if v == score)
        random.Random(f"{seed}:{score}").shuffle(slides)
        n = len(slides)
        n_test = round(n * fractions["test"]) if n >= 3 else 0
        n_val = round(n * fractions["val"]) if n >= 3 else 0
        n_test, n_val = max(n_test, 1 if n >= 3 else 0), max(n_val, 1 if n >= 3 else 0)
        for i, slide in enumerate(slides):
            split[slide] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return split


# ---------------------------------------------------------------------------
# Tiles


def iter_tiles(source: Path) -> Iterator[tuple[str, int, int, bytes]]:
    """(name, slide id, tile number, JPEG bytes) from archives and folders under `source`."""
    if not source.exists():
        raise DatasetError(
            f"{source} not found; download data/HER2_*.tar.gz from "
            "https://huggingface.co/datasets/aidosSarsembayev/adel_dataset_1"
        )
    for path in sorted(p for p in source.rglob("*") if p.is_file()):
        name = path.name.lower()
        if name.endswith((".tar", ".tar.gz", ".tgz")):
            # "r|*": a stream, gzip or not; the archives are read once, front to back.
            with tarfile.open(path, "r|*") as archive:
                for member in archive:
                    match = TILE.match(PurePosixPath(member.name).name) if member.isfile() else None
                    if match:
                        data = archive.extractfile(member).read()
                        yield PurePosixPath(member.name).name, int(match["slide"]), int(match["tile"]), data
        elif (match := TILE.match(path.name)) and not name.endswith(".part"):
            yield path.name, int(match["slide"]), int(match["tile"]), path.read_bytes()


def _priority(seed: int, slide: int, tile: int, x: int, y: int) -> int:
    digest = hashlib.blake2b(f"{seed}:{slide}:{tile}:{x}:{y}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def cut_tile(data: bytes, config: Config, slide: int, tile: int) -> list[tuple[int, int, int, bytes]]:
    """Tissue patches of one tile as (priority, x, y, JPEG bytes), at target_mpp."""
    with Image.open(io.BytesIO(data)) as image:
        width, height = image.size
        target = (max(1, round(width / config.scale)), max(1, round(height / config.scale)))
        # The decoder scales by 1/2, 1/4 or 1/8 for free; the rest is a resize.
        image.draft("RGB", target)
        rgb = image.convert("RGB")
    if rgb.size != target:
        rgb = rgb.resize(target, Image.Resampling.LANCZOS)
    pixels = np.asarray(rgb)
    density = -np.log10((pixels.min(axis=-1).astype(np.float32) + 1.0) / 256.0)
    tissue = density > config.tissue_threshold
    size = config.patch_size
    out = []
    for y in range(0, target[1] - size + 1, size):
        for x in range(0, target[0] - size + 1, size):
            if tissue[y : y + size, x : x + size].mean() < config.min_tissue_fraction:
                continue
            buffer = io.BytesIO()
            Image.fromarray(pixels[y : y + size, x : x + size]).save(buffer, "JPEG", quality=config.jpeg_quality)
            out.append((_priority(config.seed, slide, tile, x, y), x, y, buffer.getvalue()))
    return out


def prepare(config: Config, overwrite: bool = False, workers: int = 1) -> dict:
    out = config.output_dir
    if (out / "manifest.csv").exists() and not overwrite:
        raise FileExistsError(f"{out} already has a manifest; pass --overwrite")
    labels = read_labels(config.labels)
    split = split_slides(labels, config.fractions, config.seed)
    # A half-written directory must not look ready.
    (out / "manifest.csv").unlink(missing_ok=True)
    shutil.rmtree(out / "patches", ignore_errors=True)

    # Per slide, the max_per_slide patches with the lowest priority; a min-heap of negatives.
    kept: dict[int, list[tuple[int, str]]] = defaultdict(list)
    tiles_seen: dict[int, int] = defaultdict(int)
    unknown: set[int] = set()

    def store(slide: int, tile_name: str, patches: list[tuple[int, int, int, bytes]]) -> None:
        score = labels[slide]
        folder = out / "patches" / split[slide] / str(LABELS[score])
        folder.mkdir(parents=True, exist_ok=True)
        heap = kept[slide]
        for priority, x, y, jpeg in patches:
            if len(heap) >= config.max_per_slide and -heap[0][0] <= priority:
                continue
            rel = f"patches/{split[slide]}/{LABELS[score]}/{Path(tile_name).stem}_{x}_{y}.jpg"
            (out / rel).write_bytes(jpeg)
            heapq.heappush(heap, (-priority, rel))
            if len(heap) > config.max_per_slide:
                _, dropped = heapq.heappop(heap)
                (out / dropped).unlink(missing_ok=True)

    pending: list[tuple[int, str, Future]] = []
    with ProcessPoolExecutor(max_workers=workers) if workers > 1 else _Inline() as pool:
        for name, slide, tile, data in iter_tiles(config.source):
            if slide not in labels:
                unknown.add(slide)
                continue
            tiles_seen[slide] += 1
            pending.append((slide, name, pool.submit(cut_tile, data, config, slide, tile)))
            # Bounded queue: tiles are ~25 MB each.
            while len(pending) > max(2 * workers, 2):
                s, n, f = pending.pop(0)
                store(s, n, f.result())
        for s, n, f in pending:
            store(s, n, f.result())

    if not tiles_seen:
        raise DatasetError(f"{config.source}: no HER2_<slide>_<tile>.jpg tiles of labelled slides found")
    rows = []
    for slide in sorted(kept):
        score = labels[slide]
        for _, rel in sorted(kept[slide], key=lambda item: item[1]):
            rows.append({"path": rel, "slide_id": slide, "split": split[slide], "score": score,
                         "label": LABELS[score], "source": f"HER2_{slide:03d}"})
    present = set(tiles_seen)
    stats = {
        "splits": {
            s: {
                "slides": len({r["slide_id"] for r in rows if r["split"] == s}),
                "patches": sum(r["split"] == s for r in rows),
                "patches_per_score": {c: sum(r["split"] == s and r["score"] == c for r in rows) for c in SCORES},
            }
            for s in SPLITS
        },
        "labelled_slides": len(labels),
        "slides_with_tiles": len(present),
        "slides_without_tissue": sorted(present - set(kept)),
        "labelled_slides_missing": sorted(set(labels) - present),
        "unlabelled_slides_skipped": sorted(unknown),
        "tiles": sum(tiles_seen.values()),
    }
    dataset_config = {
        "task": "her2",
        "classes": list(SCORES),
        "dataset": "ADEL HER2 dataset (doi:10.5281/zenodo.15872690, hf:aidosSarsembayev/adel_dataset_1)",
        "labels": str(config.labels),
        "source": str(config.source),
        "seed": config.seed,
        "fractions": config.fractions,
        "source_mpp": config.source_mpp,
        "tissue_threshold": config.tissue_threshold,
        "min_tissue_fraction": config.min_tissue_fraction,
        "max_per_slide": config.max_per_slide,
        "split_by_slide": {str(s): split[s] for s in sorted(split)},
        "patch": {"patch_size": config.patch_size, "target_mpp": config.target_mpp},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (out / "config.json").write_text(json.dumps(dataset_config, indent=2), encoding="utf-8")
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return stats


class _Inline:
    """ProcessPoolExecutor stand-in for workers=1 (tests, debugging)."""

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def submit(self, fn, *args) -> Future:
        future: Future = Future()
        future.set_result(fn(*args))
        return future


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("ml/configs/adel.toml"))
    parser.add_argument("--source", type=Path, help="override [dataset].source: folder with the tar archives")
    parser.add_argument("--workers", type=int, default=8, help="processes decoding tiles")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output")
    args = parser.parse_args(argv)
    config = Config.load(args.config)
    if args.source:
        config.source = args.source.resolve()
    try:
        stats = prepare(config, overwrite=args.overwrite, workers=args.workers)
    except (DatasetError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{'split':<6} {'slides':>6} {'patches':>8}   patches per score {' / '.join(SCORES)}")
    for split, s in stats["splits"].items():
        print(f"{split:<6} {s['slides']:>6} {s['patches']:>8}   "
              + " / ".join(str(s["patches_per_score"][c]) for c in SCORES))
    print(f"{stats['tiles']} tiles of {stats['slides_with_tiles']} slides ({stats['labelled_slides']} labelled)")
    if stats["labelled_slides_missing"]:
        print(f"warning: no tiles for {len(stats['labelled_slides_missing'])} labelled slides "
              f"(e.g. {stats['labelled_slides_missing'][:5]}); are all archives downloaded?")
    if stats["slides_without_tissue"]:
        print(f"warning: no tissue patches in slides {stats['slides_without_tissue']}")
    if stats["unlabelled_slides_skipped"]:
        print(f"skipped {len(stats['unlabelled_slides_skipped'])} slides without a label")
    print(f"Written to {config.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
