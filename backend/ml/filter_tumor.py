"""Keep only the tumour patches of a prepared patch dataset.

    python -m ml.filter_tumor --patches ../data/adel_patches --tumor-checkpoint ../models/tumor.pt \\
        --out ../data/adel_tumor_patches [--min-prob 0.5] [--min-per-slide 10]

ADEL gives one HER2 score per slide, and ``prepare-adel`` hands it to every
tissue patch of that slide, stroma and fat included, so many training labels
are wrong. The tumour classifier (the one the worker uses to pick the patches
that count) scores every patch; patches with a tumour probability of at least
``--min-prob`` are kept. A slide with fewer kept patches than
``--min-per-slide`` keeps its most tumour-like ones, so no slide drops out of
val or test.

Writes only manifest.csv (the source columns plus ``tumor_prob``),
config.json and stats.json; the patches stay where they are and are referenced
by relative paths, like ``merge-patches`` does.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

from ml.her2match import SPLITS
from ml.model import Normalize, load_checkpoint, resolve_device
from ml.train import TrainConfig, make_loader, predict


def _spec(meta: dict) -> tuple:
    return meta.get("patch_size"), meta.get("target_mpp")


def _counts(rows: list[dict], classes: list[str]) -> dict[str, dict[str, int]]:
    out = {}
    for split in SPLITS:
        c = Counter(r["score"] for r in rows if r["split"] == split)
        out[split] = {k: c.get(k, 0) for k in classes}
    return out


def filter_tumor(
    patches: Path,
    tumor_checkpoint: Path,
    out: Path,
    min_prob: float = 0.5,
    min_per_slide: int = 10,
    splits: tuple[str, ...] = SPLITS,
    device: str = "auto",
    batch_size: int = 256,
    num_workers: int = 8,
) -> dict:
    with (patches / "manifest.csv").open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = [r for r in reader if r["split"] in splits]
    if not rows:
        raise ValueError(f"{patches}: no patches in splits {', '.join(splits)}")
    config = json.loads((patches / "config.json").read_text(encoding="utf-8"))
    classes = list(config.get("classes", []))

    dev = resolve_device(device)
    model, meta = load_checkpoint(tumor_checkpoint, dev)
    if _spec(meta) != _spec(config.get("patch", {})):
        raise ValueError(f"{tumor_checkpoint} expects patches {_spec(meta)}, {patches} has {_spec(config.get('patch', {}))}")
    normalize = Normalize(meta["normalization"]["mean"], meta["normalization"]["std"]).to(dev)
    loader_config = TrainConfig(patches_dir=patches, batch_size=batch_size, num_workers=num_workers, augment=False)
    loader = make_loader([{**r, "label": 0} for r in rows], patches, loader_config, False, dev)
    probs, _ = predict(model, normalize, loader, dev, dev.type == "cuda", len(meta["classes"]))
    tumor = probs[:, list(meta["classes"]).index("tumor")]

    by_slide: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_slide[r["slide_id"] or f"_{i}"].append(i)
    keep: set[int] = set()
    topped_up = 0
    for idx in by_slide.values():
        kept = [i for i in idx if tumor[i] >= min_prob]
        if len(kept) < min(min_per_slide, len(idx)):
            topped_up += 1
            kept = sorted(idx, key=lambda i: -tumor[i])[:min_per_slide]
        keep.update(kept)

    out.mkdir(parents=True, exist_ok=True)
    prefix = Path(os.path.relpath(patches.resolve(), out.resolve())).as_posix()
    kept_rows = [{**rows[i], "path": f"{prefix}/{rows[i]['path']}", "tumor_prob": f"{tumor[i]:.4f}"}
                 for i in range(len(rows)) if i in keep]
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[*fields, "tumor_prob"])
        writer.writeheader()
        writer.writerows(kept_rows)

    before, after = _counts(rows, classes), _counts(kept_rows, classes)
    stats = {"before": before, "after": after, "slides": len(by_slide), "slides_topped_up": topped_up}
    out_config = {
        **config,
        "tumor_filter": {
            "source": str(patches),
            "tumor_checkpoint": str(tumor_checkpoint),
            "tumor_model_version": meta.get("model_version"),
            "min_prob": min_prob,
            "min_per_slide": min_per_slide,
        },
    }
    (out / "config.json").write_text(json.dumps(out_config, indent=2), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--patches", type=Path, required=True, help="prepared dataset (manifest.csv, config.json)")
    parser.add_argument("--tumor-checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-prob", type=float, default=0.5)
    parser.add_argument("--min-per-slide", type=int, default=10)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args(argv)
    try:
        stats = filter_tumor(args.patches, args.tumor_checkpoint, args.out, args.min_prob, args.min_per_slide,
                             tuple(args.splits), args.device, args.batch_size, args.num_workers)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print("split   before -> after   per score")
    for split in SPLITS:
        b, a = stats["before"][split], stats["after"][split]
        if not sum(b.values()):
            continue
        per = " / ".join(f"{k}: {b[k]}->{a[k]}" for k in b)
        print(f"{split:<6} {sum(b.values()):>7} -> {sum(a.values()):<7} {per}")
    print(f"{stats['slides']} slides, {stats['slides_topped_up']} kept their top patches (too few above threshold)")
    print(f"Written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
