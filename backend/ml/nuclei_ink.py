"""Surgical margin ink for the nucleus analyses (Ki-67, ER, PR).

    python -m ml nuclei-ink --mil ../models/her2-mil.pt --bcdata ../data/bcdata_nuclei

The rule is the one of the HER2 model (ml/mil.py): a patch where more than
MAX_FOREIGN of the pixels have a colour the staining does not give is left
out. The list of allowed colours is wider. Stained nuclei are brown over
dense haematoxylin, blue-black, which HER2 slides hardly have, so the HER2
list alone calls clean Ki-67, ER and PR fields ink. To it are added the
colours of BCData (train) and of the Ternopil ER, PR and Ki-67 fields.

The command writes ml/annotations/nuclei_colours.json, which the worker reads,
and prints the share of clean patches that the rule would drop: BCData test,
and every Ternopil case with a list built without that case.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from app.config import REPO_ROOT
from ml.mil import INK_BINS, colour_bins, foreign_share
from ml.model import to_tensor_batch

COLOURS = Path(__file__).parent / "annotations" / "nuclei_colours.json"
MAX_FOREIGN = 0.02
QUANTILE = 0.999
INK_ONLY = "Every patch of the ROI has surgical ink or a colour that is not H-DAB staining"


@lru_cache
def load_colours(path: Path = COLOURS) -> torch.Tensor:
    """Which colour bins (ml.mil.colour_bins) the nuclear stains give."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["bins"] != INK_BINS:
        raise ValueError(f"{path} was built for {data['bins']} bins, the code uses {INK_BINS}")
    normal = torch.zeros(INK_BINS**2, dtype=torch.bool)
    normal[torch.tensor(data["normal"])] = True
    return normal


def has_ink(images: torch.Tensor, normal: torch.Tensor) -> np.ndarray:
    """Which patches of a uint8 NCHW batch to leave out."""
    return (foreign_share(images, normal) > MAX_FOREIGN).cpu().numpy()


def histogram(images: list[torch.Tensor]) -> np.ndarray:
    count = np.zeros(INK_BINS**2)
    for x in images:
        bins, stained = colour_bins(x)
        count += np.bincount(bins[stained].numpy(), minlength=INK_BINS**2)
    return count / max(count.sum(), 1)


def common(share: np.ndarray, quantile: float = QUANTILE) -> np.ndarray:
    """The most frequent colours that together make up `quantile` of the stained pixels."""
    order = share.argsort()[::-1]
    normal = np.zeros(len(share), bool)
    normal[order[: int((share[order].cumsum() < quantile * share.sum()).sum()) + 1]] = True
    return normal & (share > 0)


def _bcdata(root: Path, split: str) -> list[torch.Tensor]:
    with (root / "manifest.csv").open(encoding="utf-8", newline="") as f:
        paths = [root / row["path"] for row in csv.DictReader(f) if row["split"] == split]
    out = []
    for path in paths:
        with Image.open(path) as im:
            out.append(to_tensor_batch(np.asarray(im.convert("RGB"))[None].copy()))
    return out


def _ternopil(root: Path, size: int = 256) -> dict[str, list[torch.Tensor]]:
    """Patches of the ER, PR and Ki-67 fields at 0.5 um/px, by case."""
    from ml.allred import MARKERS, TERNOPIL_MPP, _find, read_cases

    cases: dict[str, list[torch.Tensor]] = {}
    for case in read_cases(root):
        for info in case["images"]:
            path = _find(root, info["file_path"]) if info["marker_name"] in MARKERS.values() else None
            if path is None:
                continue
            with Image.open(path) as im:
                scale = TERNOPIL_MPP[info["magnification"]] / 0.5
                shape = (round(im.width * scale), round(im.height * scale))
                rgb = np.asarray(im.convert("RGB").resize(shape, Image.Resampling.LANCZOS))
            rows, cols = rgb.shape[0] // size, rgb.shape[1] // size
            tiles = rgb[: rows * size, : cols * size].reshape(rows, size, cols, size, 3).swapaxes(1, 2)
            cases.setdefault(case["id"], []).append(to_tensor_batch(tiles.reshape(-1, size, size, 3).copy()))
    return cases


def build(mil: Path, bcdata: Path, ternopil: Path, out: Path = COLOURS) -> dict:
    her2 = torch.load(mil, map_location="cpu", weights_only=True, mmap=True)["normal_colours"].numpy()
    base = her2 | common(histogram(_bcdata(bcdata, "train")))
    cases = _ternopil(ternopil)
    shares = {name: histogram(images) for name, images in cases.items()}

    def dropped(images: list[torch.Tensor], normal: np.ndarray) -> list[int]:
        ink = np.concatenate([has_ink(x, torch.from_numpy(normal)) for x in images])
        return [int(ink.sum()), len(ink)]

    held_out = [dropped(images, base | common(sum(s for n, s in shares.items() if n != name)))
                for name, images in cases.items()]
    normal = base | common(sum(shares.values()))
    test = _bcdata(bcdata, "test")
    report = {
        "bins": INK_BINS,
        "sources": "HER2 (ADEL, NABI), BCData train, Ternopil ER / PR / Ki-67",
        "clean_patches_dropped": {
            "bcdata_test": dropped(test, normal),
            "ternopil_leave_one_case_out": np.sum(held_out, 0).tolist(),
            "bcdata_test_with_her2_colours_only": dropped(test, her2),
        },
        "normal": np.flatnonzero(normal).tolist(),
    }
    out.write_text(json.dumps(report) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mil", type=Path, default=REPO_ROOT / "models" / "her2-mil.pt", help="HER2 bundle with its colours")
    parser.add_argument("--bcdata", type=Path, default=REPO_ROOT / "data" / "bcdata_nuclei")
    parser.add_argument("--ternopil", type=Path, default=REPO_ROOT / "ternopil" / "raw" / "dataset_images_AHIHCI")
    parser.add_argument("--out", type=Path, default=COLOURS)
    args = parser.parse_args(argv)
    report = build(args.mil, args.bcdata, args.ternopil, args.out)
    print(f"{len(report['normal'])} colours -> {args.out}")
    for name, (n, total) in report["clean_patches_dropped"].items():
        print(f"{name:<36} {n} of {total} clean patches dropped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
