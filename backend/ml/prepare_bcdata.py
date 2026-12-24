"""Turn BCData (Ki-67, MICCAI 2020) into a nucleus-point dataset for ``ml train-nuclei``.

    python -m ml prepare-bcdata --config ml/configs/bcdata.toml

Source: ``BCData.zip`` from https://sites.google.com/view/bcdataset (Google
Drive; non-commercial research use). 1338 ROIs of 640 x 640 px from 394
Ki-67 slides, split by the authors into train / validation / test, with the
centre of every tumour nucleus marked as Ki-67 positive or negative
(``annotations/<split>/<positive|negative>/<n>.h5``, dataset ``coordinates``,
rows of x, y in pixels).

Images are rescaled from ``source_mpp`` (0.2239 um/px reported for the set)
to ``target_mpp``, the scale the nucleus model works at, and the points with
them. Output: ``images/<split>/<n>.png``, ``points.csv`` (image, x, y, class)
and ``manifest.csv`` (one row per image with its counts and Ki-67 index).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import sys
import tomllib
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from app.config import REPO_ROOT

CLASSES = ("negative", "positive")
SPLIT_NAMES = {"train": "train", "validation": "val", "test": "test"}
IMAGE = re.compile(r"(?:^|/)images/(?P<split>train|validation|test)/(?P<n>\d+)\.png$")


class DatasetError(ValueError):
    pass


@dataclass
class Config:
    # BCData.zip as downloaded, or the folder it was unpacked into (with BCData/ inside or not).
    source: Path
    source_mpp: float = 0.2239
    target_mpp: float = 0.5
    output_dir: Path = REPO_ROOT / "data" / "bcdata_nuclei"

    @classmethod
    def load(cls, path: Path) -> Config:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        flat = {**raw.get("dataset", {}), **raw.get("patches", {})}
        flat["output_dir"] = raw.get("output", {}).get("dir", "data/bcdata_nuclei")
        for key in ("source", "output_dir"):
            p = Path(flat[key])
            flat[key] = p if p.is_absolute() else REPO_ROOT / p
        return cls(**flat)


def _reader(source: Path):
    """name -> bytes for every file of the zip or folder, with paths relative to the BCData root."""
    if not source.exists():
        raise DatasetError(f"{source} not found; download BCData.zip from https://sites.google.com/view/bcdataset")
    if source.is_file():
        archive = zipfile.ZipFile(source)
        names = {n: n for n in archive.namelist() if not n.endswith("/")}
        return {_strip(n): (lambda n=n: archive.read(n)) for n in names}, archive
    files = {p.relative_to(source).as_posix(): p for p in source.rglob("*") if p.is_file()}
    return {_strip(n): (lambda p=p: p.read_bytes()) for n, p in files.items()}, None


def _strip(name: str) -> str:
    parts = PurePosixPath(name).parts
    return "/".join(parts[parts.index("BCData") + 1 :]) if "BCData" in parts else name


def read_points(data: bytes) -> np.ndarray:
    """(n, 2) float array of x, y from one BCData .h5 file."""
    import h5py  # only needed here; listed in requirements-ml.txt

    with h5py.File(io.BytesIO(data), "r") as f:
        if "coordinates" not in f:
            raise DatasetError(f"no 'coordinates' dataset, found {list(f)}")
        points = np.asarray(f["coordinates"], dtype=np.float64).reshape(-1, 2)
    return points


def prepare(config: Config, overwrite: bool = False) -> dict:
    out = config.output_dir
    if (out / "manifest.csv").exists() and not overwrite:
        raise FileExistsError(f"{out} already has a manifest; pass --overwrite")
    files, archive = _reader(config.source)
    try:
        images = sorted(
            ((SPLIT_NAMES[m["split"]], m["split"], int(m["n"]), name) for name in files if (m := IMAGE.search(name))),
            key=lambda t: (t[0], t[2]),
        )
        if not images:
            raise DatasetError(f"{config.source}: no images/<split>/<n>.png found")
        (out / "manifest.csv").unlink(missing_ok=True)
        shutil.rmtree(out / "images", ignore_errors=True)
        scale = config.source_mpp / config.target_mpp
        manifest, points_rows = [], []
        for split, source_split, n, name in images:
            with Image.open(io.BytesIO(files[name]())) as image:
                rgb = image.convert("RGB")
            size = (round(rgb.width * scale), round(rgb.height * scale))
            rgb = rgb.resize(size, Image.Resampling.LANCZOS)
            rel = f"images/{split}/{n}.png"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            rgb.save(out / rel)
            counts = {}
            for label, cls in enumerate(CLASSES):
                key = f"annotations/{source_split}/{cls}/{n}.h5"
                if key not in files:
                    raise DatasetError(f"{key} is missing for {name}")
                pts = read_points(files[key]()) * scale
                # Points on the very edge can fall just outside after rounding the size.
                pts = np.clip(pts, 0, [size[0] - 1e-3, size[1] - 1e-3])
                counts[cls] = len(pts)
                points_rows += [{"image": rel, "x": round(float(x), 2), "y": round(float(y), 2), "label": label}
                                for x, y in pts]
            total = counts["positive"] + counts["negative"]
            manifest.append({"path": rel, "split": split, "width": size[0], "height": size[1],
                             "negative": counts["negative"], "positive": counts["positive"],
                             "ki67_index": round(counts["positive"] / total, 4) if total else ""})
    finally:
        if archive is not None:
            archive.close()

    stats = {
        s: {
            "images": sum(r["split"] == s for r in manifest),
            "positive": sum(r["positive"] for r in manifest if r["split"] == s),
            "negative": sum(r["negative"] for r in manifest if r["split"] == s),
        }
        for s in ("train", "val", "test")
    }
    dataset_config = {
        "task": "nuclei",
        "marker": "ki67",
        "classes": list(CLASSES),
        "dataset": "BCData (Huang et al., MICCAI 2020), authors' split",
        "source": str(config.source),
        "source_mpp": config.source_mpp,
        "target_mpp": config.target_mpp,
    }
    (out / "config.json").write_text(json.dumps(dataset_config, indent=2), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    with (out / "points.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "x", "y", "label"])
        writer.writeheader()
        writer.writerows(points_rows)
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("ml/configs/bcdata.toml"))
    parser.add_argument("--source", type=Path, help="override [dataset].source")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    config = Config.load(args.config)
    if args.source:
        config.source = args.source.resolve()
    try:
        stats = prepare(config, overwrite=args.overwrite)
    except (DatasetError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{'split':<6} {'images':>6} {'positive':>9} {'negative':>9}")
    for split, s in stats.items():
        print(f"{split:<6} {s['images']:>6} {s['positive']:>9} {s['negative']:>9}")
    print(f"Written to {config.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
