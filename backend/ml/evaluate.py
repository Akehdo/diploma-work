"""Evaluate a trained run on the patch splits.

    python -m ml evaluate --run ../runs/her2-resnet50-20261209-120000 [--split test] [--checkpoint last.pt]

Writes metrics.json, predictions_<split>.csv and slides_<split>.csv into the run directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.config import REPO_ROOT
from ml.model import resolve_device
from ml.train import evaluate_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run directory with best.pt")
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--split", action="append", choices=["train", "val", "test"],
                        help="split to evaluate; repeatable (default: val and test)")
    parser.add_argument("--patches-dir", type=Path, help="default: the one the run was trained on")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args(argv)

    run_dir = args.run if args.run.is_absolute() else Path.cwd() / args.run
    patches_dir = args.patches_dir
    if patches_dir is None:
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        patches_dir = Path(config["train"]["patches_dir"])
        if not patches_dir.exists():
            # Run copied from another machine: same layout relative to the repository.
            candidate = REPO_ROOT / "data" / patches_dir.name
            patches_dir = candidate if candidate.exists() else patches_dir
    evaluate_run(
        run_dir,
        patches_dir,
        tuple(args.split or ("val", "test")),
        checkpoint=args.checkpoint,
        device=resolve_device(args.device),
        num_workers=args.num_workers,
        batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
