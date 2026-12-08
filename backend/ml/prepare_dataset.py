"""Cut HER2match slides into tissue patches with slide-level HER2 labels.

    python -m ml.prepare_dataset --config ml/configs/her2match.toml [--workers 4]

Output in ``[output].dir``:

    patches/<slide_id>/<x>_<y>.jpg   patches, named by level-0 top-left corner
    manifest.csv                     one row per patch (path, slide, split, label, coords, mpp)
    stats.json                       slides and patches per split and HER2 score
    config.json                      the settings this run used

Every patch gets the HER2 score of its slide (weak labels). The run is
deterministic: same config and slides give the same splits and patches.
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
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from openslide import OpenSlide
from PIL import Image

from app.config import REPO_ROOT
from app.patches import PatchSpec, iter_patches, plan_patches, rectangle_ring, slide_bounds
from ml.her2match import SCORES, SPLITS, SlideRecord, load_slides, split_summary, write_splits

MANIFEST_FIELDS = [
    "path",
    "slide_id",
    "split",
    "score",
    "label",
    "x",
    "y",
    "level",
    "mpp_x",
    "mpp_y",
    "tissue_fraction",
]


@dataclass
class Config:
    root: Path
    scores_csv: str = "HER2match_scores.csv"
    slide_path: str = "raw/IHC/{id:03d}.mrxs"
    split_mode: str = "authors"
    fractions: dict[str, float] = field(
        default_factory=lambda: {"train": 0.6, "val": 0.15, "test": 0.25}
    )
    seed: int = 42
    patch: PatchSpec = field(default_factory=PatchSpec)
    # Random subset per slide so big slides do not dominate; 0 keeps all.
    max_per_slide: int = 2000
    image_format: str = "jpg"
    jpeg_quality: int = 95
    output_dir: Path = REPO_ROOT / "data" / "her2match_patches"
    # Split table to commit to the repository; None writes it only to output_dir.
    splits_file: Path | None = None

    @classmethod
    def load(cls, path: Path) -> Config:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        dataset = raw.get("dataset", {})
        patches = dict(raw.get("patches", {}))
        output = raw.get("output", {})

        def repo_path(value: str | None) -> Path | None:
            if value is None:
                return None
            p = Path(value)
            return p if p.is_absolute() else REPO_ROOT / p

        sampling = {
            "max_per_slide": patches.pop("max_per_slide", 2000),
            "image_format": patches.pop("format", "jpg"),
            "jpeg_quality": patches.pop("quality", 95),
        }
        config = cls(
            root=repo_path(dataset["root"]),
            scores_csv=dataset.get("scores_csv", "HER2match_scores.csv"),
            slide_path=dataset.get("slide_path", "raw/IHC/{id:03d}.mrxs"),
            split_mode=dataset.get("split_mode", "authors"),
            seed=raw.get("seed", 42),
            patch=PatchSpec(**patches),
            output_dir=repo_path(output.get("dir", "data/her2match_patches")),
            splits_file=repo_path(output.get("splits_file")),
            **sampling,
        )
        if "fractions" in dataset:
            config.fractions = dict(dataset["fractions"])
        if config.image_format not in ("jpg", "png"):
            raise ValueError("patches.format must be 'jpg' or 'png'")
        return config

    def as_dict(self) -> dict:
        d = asdict(self)
        for key in ("root", "output_dir", "splits_file"):
            d[key] = str(d[key]) if d[key] is not None else None
        return d


@dataclass
class SlideResult:
    slide_id: int
    candidates: int
    rows: list[dict]
    grid: dict


def slide_seed(seed: int, slide_id: int) -> int:
    # Independent of processing order and of which other slides are present.
    return seed * 1_000_003 + slide_id


def process_slide(record: SlideRecord, config: Config, write: bool = True) -> SlideResult:
    with OpenSlide(str(record.path)) as slide:
        bx, by, bw, bh = slide_bounds(slide)
        grid = plan_patches(slide, rectangle_ring(bx, by, bw, bh), config.patch)
        candidates = len(grid.patches)
        if config.max_per_slide and candidates > config.max_per_slide:
            rng = random.Random(slide_seed(config.seed, record.slide_id))
            keep = sorted(rng.sample(range(candidates), config.max_per_slide))
            grid.patches = [grid.patches[i] for i in keep]

        plan = grid.plan
        slide_dir = config.output_dir / "patches" / f"{record.slide_id:03d}"
        rows = []
        refs = iter_patches(slide, grid) if write else ((ref, None) for ref in grid.patches)
        for ref, pixels in refs:
            rel = f"patches/{record.slide_id:03d}/{ref.x}_{ref.y}.{config.image_format}"
            if write:
                slide_dir.mkdir(parents=True, exist_ok=True)
                image = Image.fromarray(pixels)
                if config.image_format == "jpg":
                    image.save(config.output_dir / rel, quality=config.jpeg_quality)
                else:
                    image.save(config.output_dir / rel)
            rows.append(
                {
                    "path": rel,
                    "slide_id": record.slide_id,
                    "split": record.split,
                    "score": record.score,
                    "label": record.label,
                    "x": ref.x,
                    "y": ref.y,
                    "level": plan.level,
                    "mpp_x": round(plan.mpp_x, 6) if plan.mpp_x is not None else "",
                    "mpp_y": round(plan.mpp_y, 6) if plan.mpp_y is not None else "",
                    "tissue_fraction": round(ref.tissue_fraction, 4)
                    if ref.tissue_fraction is not None
                    else "",
                }
            )
        return SlideResult(record.slide_id, candidates, rows, grid.metadata())


def build_stats(records: list[SlideRecord], results: list[SlideResult]) -> dict:
    by_id = {r.slide_id: r for r in records}
    patches: dict[str, Counter] = {s: Counter() for s in SPLITS}
    for res in results:
        rec = by_id[res.slide_id]
        patches[rec.split][rec.score] += len(res.rows)
    slides = split_summary(records)
    return {
        "splits": {
            s: {
                "slides": sum(slides[s].values()),
                "patches": sum(patches[s].values()),
                "slides_per_score": slides[s],
                "patches_per_score": {score: patches[s][score] for score in SCORES},
            }
            for s in SPLITS
        },
        "slides": {
            str(res.slide_id): {
                "split": by_id[res.slide_id].split,
                "score": by_id[res.slide_id].score,
                "candidates": res.candidates,
                "patches": len(res.rows),
                "grid": res.grid,
            }
            for res in results
        },
    }


def prepare(
    config: Config,
    workers: int = 1,
    overwrite: bool = False,
    dry_run: bool = False,
    limit: int | None = None,
) -> dict:
    records = load_slides(
        config.root,
        config.scores_csv,
        config.slide_path,
        config.split_mode,
        config.fractions,
        config.seed,
    )
    if limit:
        records = records[:limit]

    out = config.output_dir
    if not dry_run:
        if (out / "manifest.csv").exists():
            if not overwrite:
                raise FileExistsError(f"{out} already has a manifest; pass --overwrite")
            shutil.rmtree(out / "patches", ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)

    args = [(r, config, not dry_run) for r in records]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(process_slide, *zip(*args)))
    else:
        results = [process_slide(*a) for a in args]
    results.sort(key=lambda r: r.slide_id)
    stats = build_stats(records, results)

    if not dry_run:
        with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            for res in results:
                writer.writerows(res.rows)
        (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        (out / "config.json").write_text(json.dumps(config.as_dict(), indent=2), encoding="utf-8")
        write_splits(records, out / "splits.csv")
        if config.splits_file is not None:
            write_splits(records, config.splits_file)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1, help="slides processed in parallel")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output")
    parser.add_argument("--dry-run", action="store_true", help="count patches, write nothing")
    parser.add_argument("--limit", type=int, help="only the first N slides (for a quick check)")
    args = parser.parse_args(argv)

    config = Config.load(args.config)
    stats = prepare(config, args.workers, args.overwrite, args.dry_run, args.limit)

    print(f"{'split':<6} {'slides':>6} {'patches':>8}   patches per score {' / '.join(SCORES)}")
    for split, s in stats["splits"].items():
        per_score = " / ".join(str(s["patches_per_score"][score]) for score in SCORES)
        print(f"{split:<6} {s['slides']:>6} {s['patches']:>8}   {per_score}")
    if not args.dry_run:
        print(f"Written to {config.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
