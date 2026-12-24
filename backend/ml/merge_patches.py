"""Train on several prepared patch datasets at once.

    python -m ml merge-patches --main ../data/adel_patches --extra ../data/nabi_patches \\
        --out ../data/nabi_adel_patches

Writes only a manifest and config.json; the patches stay where they are and
are referenced by relative paths. The ``--main`` dataset keeps its train, val
and test splits, so model selection and the test metrics of ``ml train`` are
those of the main dataset (which should have slide ids). The train and val
patches of every ``--extra`` dataset are added to train; its test patches are
left out and can be evaluated on their own with ``ml evaluate``.
All datasets must have the same classes and patch spec.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

from ml.her2match import SPLITS

FIELDS = ["path", "slide_id", "split", "score", "label", "source", "dataset"]
# Slide ids of extra datasets are shifted by this, so they cannot clash with the main one.
ID_OFFSET = 1_000_000


def _load(patches_dir: Path) -> tuple[list[dict], dict]:
    manifest = patches_dir / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} not found; prepare that dataset first")
    with manifest.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    config = json.loads((patches_dir / "config.json").read_text(encoding="utf-8"))
    return rows, config


def merge(main: Path, extras: list[Path], out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    main_rows, main_config = _load(main)
    spec = (main_config.get("classes"), main_config.get("patch"))
    merged: list[dict] = []
    sources = []
    for index, directory in enumerate([main, *extras]):
        rows, config = (main_rows, main_config) if index == 0 else _load(directory)
        if (config.get("classes"), config.get("patch")) != spec:
            raise ValueError(f"{directory}: classes or patch spec differ from {main}")
        prefix = Path(os.path.relpath(directory.resolve(), out.resolve())).as_posix()
        for r in rows:
            split = r["split"]
            if index:
                if split == "test":
                    continue
                split = "train"
            slide = r["slide_id"]
            if index and slide:
                slide = str(int(slide) + ID_OFFSET * index)
            merged.append({**{k: r.get(k, "") for k in FIELDS}, "path": f"{prefix}/{r['path']}",
                           "slide_id": slide, "split": split, "dataset": directory.name})
        sources.append({"dir": str(directory), "dataset": config.get("dataset"), "role": "main" if index == 0 else "extra"})

    stats = {s: dict(Counter(r["dataset"] for r in merged if r["split"] == s)) for s in SPLITS}
    config = {**{k: main_config[k] for k in ("task", "classes", "patch") if k in main_config},
              "dataset": " + ".join(str(s["dataset"]) for s in sources), "merged_from": sources}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(merged)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--main", type=Path, required=True, help="dataset whose val and test splits are kept")
    parser.add_argument("--extra", type=Path, nargs="+", required=True, help="datasets added to train")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        stats = merge(args.main, args.extra, args.out)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for split, counts in stats.items():
        print(f"{split:<6} " + ", ".join(f"{k}: {v}" for k, v in counts.items()))
    print(f"Written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
