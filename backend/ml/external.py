"""Score whole slides of another dataset with a trained HER2 model.

    python -m ml external --run ../runs/<her2 run> --patches-dir ../data/her2match_patches \\
        [--tumor-checkpoint ../models/tumor.pt]

Every slide of the prepared dataset is used, whatever its split, when none of
them was seen in training. After fine-tuning on that dataset, pass --splits test
to score only its held-out slides. Slides are scored exactly as the analysis worker scores
an ROI (ml/scoring.py): only tumour patches count when a tumour model is
given, and the score is the highest class held by more than 10 % of them.

Writes external_<dataset>.json and external_<dataset>.csv into the run directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from ml.metrics import format_confusion, summarize
from ml.model import Normalize, load_checkpoint, resolve_device
from ml.scoring import score_roi
from ml.train import TrainConfig, make_loader, predict, read_manifest


def _spec(meta: dict) -> tuple:
    return meta.get("patch_size"), meta.get("target_mpp")


def evaluate_external(
    run_dir: Path,
    patches_dir: Path,
    tumor_checkpoint: Path | None = None,
    checkpoint: str = "best.pt",
    device: str = "auto",
    batch_size: int = 128,
    num_workers: int = 4,
    tumor_threshold: float = 0.5,
    min_share: float = 0.10,
    splits: tuple[str, ...] | None = None,
) -> dict:
    dev = resolve_device(device)
    rows = read_manifest(patches_dir)
    if splits:
        rows = [r for r in rows if r["split"] in splits]
        if not rows:
            raise ValueError(f"{patches_dir}: no patches in splits {', '.join(splits)}")
    if not rows or any(r["slide_id"] is None for r in rows):
        raise ValueError(f"{patches_dir}: slide ids are needed to score slides")
    dataset = json.loads((patches_dir / "config.json").read_text(encoding="utf-8"))
    patch = dataset.get("patch", {})
    loader_config = TrainConfig(patches_dir=patches_dir, batch_size=batch_size, num_workers=num_workers, augment=False)

    def run(path: Path) -> tuple[np.ndarray, dict]:
        model, meta = load_checkpoint(path, dev)
        if _spec(meta) != _spec(patch):
            raise ValueError(f"{path} expects patches (px, um/px) {_spec(meta)}, {patches_dir} has {_spec(patch)}")
        normalize = Normalize(meta["normalization"]["mean"], meta["normalization"]["std"]).to(dev)
        # Labels are HER2 scores; the loss computed from them is not used.
        loader = make_loader([{**r, "label": 0} for r in rows], patches_dir, loader_config, False, dev)
        probs, _ = predict(model, normalize, loader, dev, True, len(meta["classes"]))
        return probs, meta

    probs, meta = run(run_dir / checkpoint)
    classes = list(meta["classes"])
    tumor, tumor_meta = None, None
    if tumor_checkpoint is not None:
        tumor_probs, tumor_meta = run(tumor_checkpoint)
        tumor = tumor_probs[:, list(tumor_meta["classes"]).index("tumor")]

    by_slide: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_slide[r["slide_id"]].append(i)
    slides = []
    for slide_id, idx in sorted(by_slide.items()):
        result = score_roi(probs[idx], classes, None if tumor is None else tumor[idx], tumor_threshold, min_share)
        slides.append(
            {
                "slide_id": slide_id,
                "label": rows[idx[0]]["label"],
                "score": classes[rows[idx[0]]["label"]],
                "pred_score": result.score,
                "basis": result.basis,
                "patches": len(idx),
                "counted": result.counted,
                "class_shares": result.class_shares,
            }
        )
    metrics = summarize([s["label"] for s in slides], [classes.index(s["pred_score"]) for s in slides], classes)
    report = {
        "model_version": meta["model_version"],
        "tumor_model_version": tumor_meta["model_version"] if tumor_meta else None,
        "dataset": patches_dir.name,
        "splits": list(splits) if splits else None,
        "min_share": min_share,
        "tumor_threshold": tumor_threshold if tumor_meta else None,
        "slide": metrics,
        "slides": slides,
    }
    name = f"external_{patches_dir.name}" + (f"_{'-'.join(splits)}" if splits else "")
    (run_dir / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (run_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["slide_id", "score", "pred_score", "basis", "patches", "counted", *[f"share_{c}" for c in classes]])
        for s in slides:
            writer.writerow([s["slide_id"], s["score"], s["pred_score"], s["basis"], s["patches"], s["counted"],
                             *[s["class_shares"][c] for c in classes]])
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run directory with best.pt")
    parser.add_argument("--patches-dir", type=Path, required=True, help="output of `ml prepare`")
    parser.add_argument("--tumor-checkpoint", type=Path, help="count only patches this model calls tumour")
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"),
                        help="score only these splits (after fine-tuning on this dataset: test)")
    args = parser.parse_args(argv)
    report = evaluate_external(
        args.run, args.patches_dir, args.tumor_checkpoint, args.checkpoint, args.device, args.batch_size,
        args.num_workers, splits=tuple(args.splits) if args.splits else None,
    )
    for s in report["slides"]:
        mark = " " if s["score"] == s["pred_score"] else "x"
        print(f"{mark} slide {s['slide_id']:>4}  {s['score']:<3} -> {s['pred_score']:<3} "
              f"({s['counted']}/{s['patches']} patches, {s['basis']})")
    m = report["slide"]
    print(f"\n{m['n']} slides: accuracy {m['accuracy']:.3f}, macro-F1 {m['macro_f1']:.3f}, QWK {m['qwk']:.3f}")
    print(format_confusion(m["confusion_matrix"], m["classes"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
