"""Turn HER2-IHC-40x (Nabi et al., 2025) into a patch dataset for ``ml train``.

    python -m ml prepare-nabi --config ml/configs/nabi.toml

Source: https://zenodo.org/records/15179608, file ``her2-ihc-40x-wsi.zip``
(107 slides, split into train and test by slide *before* patches were cut).
The other file, ``her2-ihc-40x-patch.zip``, is split patch by patch, so tiles
of one slide sit in both train and test; it is rejected here.

A source tile is 1024 px at about 0.125 um/px (128 um), i.e. exactly one
256 px patch at 0.5 um/px, the grid the analysis worker uses.

What the release does not have is slide ids. Two consequences:

* only patch metrics can be computed (``slide_id`` is empty in the manifest);
  slide metrics come from another dataset, see ``ml external``;
* validation cannot be made slide-disjoint. It is one contiguous run of file
  numbers per class instead of random files, on the assumption that
  neighbouring numbers come from the same region. Treat validation as
  optimistic; the authors' test split is never used for model selection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import shutil
import sys
import tempfile
import tomllib
import zipfile
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from PIL import Image

from app.config import REPO_ROOT
from ml.her2match import LABELS, SCORES, SPLITS

NAME = re.compile(r"^her2-(?P<score>0|1\+|2\+|3\+)-score_(?P<split>train|test)_(?P<number>\d+)\.(png|jpe?g)$", re.I)
FOLDER = re.compile(r"^class_(?P<score>0|1\+|2\+|3\+)$", re.I)
MANIFEST_FIELDS = ["path", "slide_id", "split", "score", "label", "source"]
# Patches per split in the slide-level release (Table 5 of the paper).
PUBLISHED = {"train": 8093, "test": 1847}
# The slide-level archive has 12 tiles whose name and folder disagree, the
# patch-level one about 10 %.
MAX_MISLABELLED = 0.01


class DatasetError(ValueError):
    pass


@dataclass
class Config:
    # her2-ihc-40x-wsi.zip as downloaded, or a folder it was unpacked into.
    source: Path
    val_fraction: float = 0.15
    seed: int = 42
    source_mpp: float = 0.125
    patch_size: int = 256
    target_mpp: float = 0.5
    jpeg_quality: int = 95
    output_dir: Path = REPO_ROOT / "data" / "nabi_patches"

    @classmethod
    def load(cls, path: Path) -> Config:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        flat = {"seed": raw.get("seed", 42), **raw.get("dataset", {}), **raw.get("patches", {})}
        flat["jpeg_quality"] = flat.pop("quality", 95)
        flat["output_dir"] = raw.get("output", {}).get("dir", "data/nabi_patches")
        for key in ("source", "output_dir"):
            p = Path(flat[key])
            flat[key] = p if p.is_absolute() else REPO_ROOT / p
        config = cls(**flat)
        if not 0 < config.val_fraction < 1:
            raise ValueError("val_fraction must be between 0 and 1")
        return config


@dataclass(frozen=True)
class Tile:
    name: str
    score: str
    split: str
    number: int
    read: Callable[[], bytes]


def parse_tile(path: str, read: Callable[[], bytes]) -> tuple[Tile, bool] | None:
    """Tile and whether file name and folder agree on the score; None for other files."""
    parts = PurePosixPath(path).parts
    match = NAME.match(parts[-1]) if parts else None
    folder = FOLDER.match(parts[-2]) if len(parts) > 1 else None
    if not match or not folder or "__MACOSX" in parts:
        return None
    tile = Tile(parts[-1], folder["score"], match["split"].lower(), int(match["number"]), read)
    return tile, match["score"] == folder["score"]


@contextmanager
def open_source(source: Path) -> Iterator[list[tuple[Tile, bool]]]:
    """Tiles of the archive (zips inside a zip) or of an unpacked folder."""
    if not source.exists():
        raise DatasetError(f"{source} not found; download her2-ihc-40x-wsi.zip from https://zenodo.org/records/15179608")
    opened: list = []
    found: list[tuple[Tile, bool]] = []

    def check(path: str) -> None:
        if "patch-based" in path.lower() or path.lower().endswith("_data_patch.zip"):
            raise DatasetError(
                f"{path}: this is the patch-level split, where tiles of one slide are in both train and test. "
                "Use her2-ihc-40x-wsi.zip."
            )

    def add(path: str, read: Callable[[], bytes]) -> None:
        parsed = parse_tile(path, read)
        if parsed:
            found.append(parsed)

    def scan_zip(file) -> None:
        archive = zipfile.ZipFile(file)
        opened.append(archive)
        for info in archive.infolist():
            if info.is_dir():
                continue
            check(info.filename)
            if info.filename.lower().endswith(".zip"):
                # Random access inside a compressed member is slow: unpack it once.
                inner = tempfile.TemporaryFile()
                opened.append(inner)
                with archive.open(info) as src:
                    shutil.copyfileobj(src, inner, 1 << 20)
                scan_zip(inner)
            else:
                add(info.filename, lambda a=archive, i=info: a.read(i))

    try:
        if source.is_file():
            scan_zip(source)
        else:
            for path in sorted(p for p in source.rglob("*") if p.is_file()):
                rel = path.relative_to(source).as_posix()
                check(f"{source.name}/{rel}")
                if path.suffix.lower() == ".zip":
                    scan_zip(path)
                else:
                    add(rel, path.read_bytes)
        yield found
    finally:
        for item in reversed(opened):
            item.close()


def validation_names(tiles: list[Tile], fraction: float, seed: int) -> set[str]:
    """One contiguous run of file numbers per class, at a seeded position."""
    names: set[str] = set()
    for score in SCORES:
        ordered = sorted((t for t in tiles if t.score == score), key=lambda t: (t.number, t.name))
        if len(ordered) < 2:
            continue
        size = min(max(1, round(len(ordered) * fraction)), len(ordered) - 1)
        start = random.Random(f"{seed}:{score}").randint(0, len(ordered) - size)
        names.update(t.name for t in ordered[start : start + size])
    return names


def prepare(config: Config, overwrite: bool = False) -> dict:
    out = config.output_dir
    if (out / "manifest.csv").exists() and not overwrite:
        raise FileExistsError(f"{out} already has a manifest; pass --overwrite")

    with open_source(config.source) as found:
        if not found:
            raise DatasetError(f"{config.source}: no class_*/her2-*-score_*.png tiles found")
        mislabelled = sorted(t.name for t, agrees in found if not agrees)
        if len(mislabelled) > MAX_MISLABELLED * len(found):
            raise DatasetError(
                f"{len(mislabelled)} of {len(found)} tiles have different scores in their name and folder; "
                "this looks like the patch-level split. Use her2-ihc-40x-wsi.zip."
            )
        tiles = [t for t, agrees in found if agrees]
        duplicates = [n for n, c in Counter(t.name.lower() for t in tiles).items() if c > 1]
        if duplicates:
            raise DatasetError(f"{len(duplicates)} file names occur twice, e.g. {duplicates[0]}; is the set unpacked twice?")
        for split in ("train", "test"):
            if not any(t.split == split for t in tiles):
                raise DatasetError(f"No {split} tiles in {config.source}")

        val = validation_names([t for t in tiles if t.split == "train"], config.val_fraction, config.seed)
        shutil.rmtree(out / "patches", ignore_errors=True)
        # A half-written directory must not look ready.
        (out / "manifest.csv").unlink(missing_ok=True)

        rows, digests = [], {"train": set(), "test": set()}
        for tile in sorted(tiles, key=lambda t: (t.split, t.score, t.number, t.name)):
            split = "val" if tile.name in val else tile.split
            data = tile.read()
            digests[tile.split].add(hashlib.sha256(data).digest())
            rel = f"patches/{split}/{LABELS[tile.score]}/{Path(tile.name).stem}.jpg"
            target = out / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(io.BytesIO(data)) as image:
                rgb = image.convert("RGB")
            expected = round(config.patch_size * config.target_mpp / config.source_mpp)
            if rgb.size != (expected, expected):
                raise DatasetError(f"{tile.name}: {rgb.size[0]}x{rgb.size[1]} px, expected {expected}x{expected}")
            rgb.resize((config.patch_size, config.patch_size), Image.Resampling.LANCZOS).save(
                target, quality=config.jpeg_quality
            )
            rows.append({"path": rel, "slide_id": "", "split": split, "score": tile.score,
                         "label": LABELS[tile.score], "source": tile.name})

    published_split = Counter(t.split for t, _ in found)
    stats = {
        "splits": {
            s: {
                "patches": sum(r["split"] == s for r in rows),
                "patches_per_score": {c: sum(r["split"] == s and r["score"] == c for r in rows) for c in SCORES},
            }
            for s in SPLITS
        },
        "source_tiles": dict(published_split),
        "matches_published_counts": dict(published_split) == PUBLISHED,
        "dropped_mislabelled": mislabelled,
        "identical_tiles_in_train_and_test": len(digests["train"] & digests["test"]),
    }
    dataset_config = {
        "task": "her2",
        "classes": list(SCORES),
        "dataset": "HER2-IHC-40x, slide-level split (doi:10.5281/zenodo.15179608)",
        "source": str(config.source),
        "seed": config.seed,
        "val_fraction": config.val_fraction,
        "source_mpp": config.source_mpp,
        "patch": {"patch_size": config.patch_size, "target_mpp": config.target_mpp},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (out / "config.json").write_text(json.dumps(dataset_config, indent=2), encoding="utf-8")
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("ml/configs/nabi.toml"))
    parser.add_argument("--source", type=Path, help="override [dataset].source: the zip or an unpacked folder")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output")
    args = parser.parse_args(argv)
    config = Config.load(args.config)
    if args.source:
        config.source = args.source.resolve()
    try:
        stats = prepare(config, overwrite=args.overwrite)
    except (DatasetError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{'split':<6} {'patches':>8}   patches per score {' / '.join(SCORES)}")
    for split, s in stats["splits"].items():
        print(f"{split:<6} {s['patches']:>8}   " + " / ".join(str(s["patches_per_score"][c]) for c in SCORES))
    if stats["dropped_mislabelled"]:
        print(f"dropped {len(stats['dropped_mislabelled'])} tiles whose name and folder disagree on the score")
    if not stats["matches_published_counts"]:
        print(f"warning: found {stats['source_tiles']}, the paper lists {PUBLISHED}")
    if stats["identical_tiles_in_train_and_test"]:
        print(f"warning: {stats['identical_tiles_in_train_and_test']} identical tiles in train and test")
    print(f"Written to {config.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
