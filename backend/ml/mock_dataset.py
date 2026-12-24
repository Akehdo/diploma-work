"""Small fake HER2match for developing the pipeline without the real slides.

    python -m ml.mock_dataset --out ../data/mock_her2match

Writes pyramidal TIFFs (0.25 mpp, downsamples 1/2/4) with blob-shaped
"tissue" on pale glass, and a scores CSV in the same format as the Zenodo
release. Stronger HER2 scores get darker brown (DAB-like) staining, so a model
has something to learn. Requires tifffile (in requirements-dev.txt).
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np

from ml.her2match import SCORES

GLASS = np.array([251, 250, 252], dtype=np.float32)
HEMATOXYLIN = np.array([120, 110, 175], dtype=np.float32)
DAB = np.array([120, 70, 35], dtype=np.float32)
# Share of DAB in the stain for scores 0, 1+, 2+, 3+.
DAB_SHARE = (0.0, 0.3, 0.6, 0.9)
AUTHOR_SPLIT_NAMES = {"train": "training", "val": "validation", "test": "test"}


def make_slide(rng: np.random.Generator, width: int, height: int, score: str) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    tissue = np.zeros((height, width), dtype=bool)
    for _ in range(int(rng.integers(2, 5))):
        cx, cy = rng.uniform(0.2, 0.8) * width, rng.uniform(0.2, 0.8) * height
        rx, ry = rng.uniform(0.1, 0.3) * width, rng.uniform(0.1, 0.3) * height
        tissue |= ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0

    share = DAB_SHARE[SCORES.index(score)]
    stain = (1 - share) * HEMATOXYLIN + share * DAB
    noise = rng.normal(0, 12, size=(height, width, 1)).astype(np.float32)
    image = np.where(tissue[..., None], stain + noise, GLASS + noise / 12)
    return np.clip(image, 0, 255).astype(np.uint8)


def write_pyramid(path: Path, image: np.ndarray, mpp: float = 0.25, levels: int = 3) -> None:
    import tifffile

    path.parent.mkdir(parents=True, exist_ok=True)
    with tifffile.TiffWriter(path) as tw:
        for level in range(levels):
            factor = 2**level
            px_per_cm = 1e4 / (mpp * factor)
            tw.write(
                np.ascontiguousarray(image[::factor, ::factor]),
                tile=(256, 256),
                photometric="rgb",
                compression="zlib",
                subfiletype=0 if level == 0 else 1,
                resolution=(px_per_cm, px_per_cm),
                resolutionunit="CENTIMETER",
            )


def make_dataset(
    out: Path,
    slides_per_score: int = 3,
    width: int = 3072,
    height: int = 2048,
    seed: int = 0,
) -> Path:
    """Write the fake dataset and return the path of its scores CSV."""
    rng = np.random.default_rng(seed)
    order = random.Random(seed)
    slide_id = 0
    rows = []
    for score in SCORES:
        # One test and one validation slide per score, the rest for training.
        splits = ["test", "val"] + ["train"] * max(slides_per_score - 2, 0)
        for split in splits[:slides_per_score]:
            slide_id += 1 + (order.random() < 0.2)  # gaps in ids, like the real data
            write_pyramid(out / "raw" / "IHC" / f"{slide_id:03d}.tif", make_slide(rng, width, height, score))
            rows.append((slide_id, score, AUTHOR_SPLIT_NAMES[split]))

    csv_path = out / "HER2match_scores.csv"
    lines = ["slide ID;HER score;set"] + [f"{i};{s};{split}" for i, s, split in rows]
    # Same encoding as the Zenodo file: UTF-8 with BOM, ';' separated.
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return csv_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--slides-per-score", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    csv_path = make_dataset(args.out, args.slides_per_score, seed=args.seed)
    print(f"Mock dataset written to {args.out} ({csv_path.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
