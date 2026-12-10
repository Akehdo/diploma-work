"""Cut tumour / non-tumour annotations into patches for the tumour model.

    python -m ml prepare-annotations --config ml/configs/tumor.toml

Input is the file served by ``GET /api/annotations`` (slide paths relative
to the slide library, ROI polygons in level-0 px), committed as
``backend/ml/annotations/tumor.json``. Each annotated region is cut with the
same grid as an analysis ROI, keeping patches that lie inside the polygon and
on tissue. Slides, not patches, are split into train / val / test, so
patches of one slide never end up on both sides.

Output directory (consumed by ``python -m ml train``):

    patches/<slide>/<label>_<x>_<y>.jpg
    manifest.csv      path, slide_id, slide, split, label, group, roi_label, x, y, ...
    stats.json        regions and patches per split and class
    config.json       task, classes and the patch spec (copied into the checkpoint)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import tomllib
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from openslide import OpenSlide
from PIL import Image

from app.config import REPO_ROOT
from app.patches import PatchSpec, iter_patches, plan_patches, roi_ring, tissue_mask

CLASSES = ("non_tumor", "tumor")
SPLITS = ("train", "val", "test")
MANIFEST_FIELDS = [
    "path",
    "slide_id",
    "slide",
    "split",
    "label",
    "group",
    "roi_label",
    "review",
    "x",
    "y",
    "level",
    "mpp_x",
    "tissue_fraction",
]


@dataclass
class Config:
    annotations: Path
    # Root the annotation paths are relative to (the slide library).
    root: Path
    include_drafts: bool = True
    fractions: dict[str, float] = field(default_factory=lambda: {"train": 0.6, "val": 0.2, "test": 0.2})
    seed: int = 42
    # Annotations should lie on their class, so most of a patch must be inside.
    patch: PatchSpec = field(default_factory=lambda: PatchSpec(min_roi_fraction=0.75, min_tissue_fraction=0.5))
    # Random subset per region so one big region does not dominate; 0 keeps all.
    max_per_roi: int = 300
    jpeg_quality: int = 95
    output_dir: Path = REPO_ROOT / "data" / "tumor_patches"

    @classmethod
    def load(cls, path: Path) -> Config:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        data, patches, output = raw.get("data", {}), dict(raw.get("patches", {})), raw.get("output", {})

        def repo_path(value: str) -> Path:
            p = Path(value)
            return p if p.is_absolute() else REPO_ROOT / p

        config = cls(
            annotations=repo_path(data["annotations"]),
            root=repo_path(data["root"]),
            include_drafts=data.get("include_drafts", True),
            seed=raw.get("seed", 42),
            max_per_roi=patches.pop("max_per_roi", 300),
            jpeg_quality=patches.pop("quality", 95),
            patch=PatchSpec(**{"min_roi_fraction": 0.75, "min_tissue_fraction": 0.5, **patches}),
            output_dir=repo_path(output.get("dir", "data/tumor_patches")),
        )
        if "fractions" in data:
            config.fractions = dict(data["fractions"])
        if set(config.fractions) != set(SPLITS) or abs(sum(config.fractions.values()) - 1) > 1e-6:
            raise ValueError("fractions must give train, val and test summing to 1")
        return config

    def as_dict(self) -> dict:
        d = asdict(self)
        for key in ("annotations", "root", "output_dir"):
            d[key] = str(d[key])
        return d


def split_slides(paths: list[str], fractions: dict[str, float], seed: int) -> dict[str, str]:
    """Seeded split of slide paths; every split gets at least one slide when possible."""
    order = sorted(paths)
    random.Random(seed).shuffle(order)
    n = len(order)
    n_val = max(1, round(n * fractions["val"])) if n >= 3 else 0
    n_test = max(1, round(n * fractions["test"])) if n >= 3 else 0
    split = {}
    for i, path in enumerate(order):
        split[path] = "val" if i < n_val else "test" if i < n_val + n_test else "train"
    return split


def load_annotations(config: Config) -> list[dict]:
    data = json.loads(config.annotations.read_text(encoding="utf-8"))
    if data.get("format") != 1:
        raise ValueError(f"{config.annotations}: unsupported annotation format {data.get('format')!r}")
    slides = []
    for slide in data["slides"]:
        rois = [
            r
            for r in slide["rois"]
            if r["label"] in CLASSES and (config.include_drafts or r["review"] == "verified")
        ]
        if rois:
            slides.append({**slide, "rois": rois})
    return slides


def process_slide(slide: dict, slide_id: int, split: str, config: Config, write: bool) -> tuple[list[dict], list[dict]]:
    """Patch rows and per-region summaries of one slide."""
    rows, regions = [], []
    with OpenSlide(str(config.root / slide["path"])) as osr:
        spec = config.patch
        tissue = None
        if spec.min_tissue_fraction > 0:
            tissue = tissue_mask(osr, spec.thumbnail_size, spec.tissue_threshold, spec.min_tissue_threshold,
                                 spec.tissue_method)
        for roi in slide["rois"]:
            grid = plan_patches(osr, roi_ring(roi["geometry"]), spec, tissue=tissue)
            candidates = len(grid.patches)
            if config.max_per_roi and candidates > config.max_per_roi:
                rng = random.Random(f"{config.seed}:{roi['id']}")
                grid.patches = sorted(rng.sample(grid.patches, config.max_per_roi), key=lambda p: (p.row, p.col))
            regions.append({"slide": slide["path"], "roi": roi["id"], "label": roi["label"],
                            "review": roi["review"], "candidates": candidates, "kept": len(grid.patches)})
            folder = Path(slide["path"]).with_suffix("").as_posix()
            refs = iter_patches(osr, grid) if write else ((ref, None) for ref in grid.patches)
            for ref, pixels in refs:
                rel = f"patches/{folder}/{roi['label']}_{ref.x}_{ref.y}.jpg"
                if write:
                    target = config.output_dir / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(pixels).save(target, quality=config.jpeg_quality)
                rows.append(
                    {
                        "path": rel,
                        "slide_id": slide_id,
                        "slide": slide["path"],
                        "split": split,
                        "label": CLASSES.index(roi["label"]),
                        "group": roi["id"],
                        "roi_label": roi["label"],
                        "review": roi["review"],
                        "x": ref.x,
                        "y": ref.y,
                        "level": grid.plan.level,
                        "mpp_x": round(grid.plan.mpp_x, 6) if grid.plan.mpp_x is not None else "",
                        "tissue_fraction": round(ref.tissue_fraction, 4) if ref.tissue_fraction is not None else "",
                    }
                )
    return rows, regions


def prepare(config: Config, overwrite: bool = False, dry_run: bool = False) -> dict:
    slides = load_annotations(config)
    if not slides:
        raise ValueError(f"{config.annotations}: no tumor / non_tumor regions to use")
    splits = split_slides([s["path"] for s in slides], config.fractions, config.seed)

    out = config.output_dir
    if not dry_run:
        if (out / "manifest.csv").exists():
            if not overwrite:
                raise FileExistsError(f"{out} already has a manifest; pass --overwrite")
            shutil.rmtree(out / "patches", ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)

    rows, regions = [], []
    for slide_id, slide in enumerate(sorted(slides, key=lambda s: s["path"])):
        r, g = process_slide(slide, slide_id, splits[slide["path"]], config, write=not dry_run)
        rows += r
        regions += g

    stats = {"classes": list(CLASSES), "splits": {}}
    for split in SPLITS:
        part = [r for r in rows if r["split"] == split]
        per_class = Counter(r["roi_label"] for r in part)
        stats["splits"][split] = {
            "slides": sorted({r["slide"] for r in part}),
            "regions": len({r["group"] for r in part}),
            "patches": len(part),
            "per_class": {c: per_class[c] for c in CLASSES},
        }
    stats["empty_regions"] = [g for g in regions if g["kept"] == 0]

    if not dry_run:
        with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        (out / "stats.json").write_text(json.dumps({**stats, "regions": regions}, indent=2), encoding="utf-8")
        dataset_config = {"task": "tumor", "classes": list(CLASSES), **config.as_dict()}
        (out / "config.json").write_text(json.dumps(dataset_config, indent=2), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output directory")
    parser.add_argument("--dry-run", action="store_true", help="plan patches without writing them")
    parser.add_argument("--verified-only", action="store_true", help="skip draft regions")
    args = parser.parse_args(argv)
    config = Config.load(args.config)
    if args.verified_only:
        config.include_drafts = False
    stats = prepare(config, overwrite=args.overwrite, dry_run=args.dry_run)

    print(f"{'split':<6} {'slides':>6} {'regions':>8} {'patches':>8}   {' / '.join(CLASSES)}")
    for split, s in stats["splits"].items():
        print(f"{split:<6} {len(s['slides']):>6} {s['regions']:>8} {s['patches']:>8}   "
              + " / ".join(str(s["per_class"][c]) for c in CLASSES))
    for g in stats["empty_regions"]:
        print(f"warning: region {g['roi']} ({g['label']}) on {g['slide']} gave no patches")
    if not args.dry_run:
        print(f"\nWritten to {config.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
