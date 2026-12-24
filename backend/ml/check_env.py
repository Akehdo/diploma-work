"""Check that a machine is ready: GPU, libraries, dataset and prepared patches.

    python -m ml check [--prepare-config ml/configs/her2match.toml] [--train-config ml/configs/train_her2.toml]

Exits with code 1 if something required is missing, so it can gate a script.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

OK, WARN, FAIL = "ok", "warn", "FAIL"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prepare-config", type=Path, default=Path("ml/configs/her2match.toml"))
    parser.add_argument("--train-config", type=Path, default=Path("ml/configs/train_her2.toml"))
    parser.add_argument("--cpu-ok", action="store_true", help="do not fail without a GPU")
    args = parser.parse_args(argv)

    failed = False

    def report(status: str, what: str, detail: str = "") -> None:
        nonlocal failed
        failed |= status == FAIL
        print(f"[{status:>4}] {what}" + (f": {detail}" if detail else ""))

    report(OK, "python", f"{platform.python_version()} on {platform.platform()}")

    try:
        import torch
        import torchvision
    except ImportError as exc:
        report(FAIL, "torch", f"not installed ({exc}); pip install -r requirements-ml.txt")
        return 1
    report(OK, "torch", f"{torch.__version__}, torchvision {torchvision.__version__}, CUDA build {torch.version.cuda}")

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            report(OK, f"cuda:{i}", f"{props.name}, {props.total_memory / 2**30:.1f} GiB, capability {props.major}.{props.minor}")
        try:
            x = torch.randn(256, 256, device="cuda")
            (x @ x).sum().item()
            report(OK, "cuda matmul", "works")
        except Exception as exc:  # driver / arch mismatch shows up here
            report(FAIL, "cuda matmul", str(exc))
        report(OK, "cudnn", str(torch.backends.cudnn.version()))
        report(OK, "bf16", str(torch.cuda.is_bf16_supported()))
    else:
        report(WARN if args.cpu_ok else FAIL, "cuda", "not available (nvidia-smi? docker --gpus all?)")

    try:
        import openslide

        report(OK, "openslide", f"{openslide.__library_version__}")
    except Exception as exc:
        report(FAIL, "openslide", str(exc))

    from ml.her2match import MetadataError, load_slides, split_summary
    from ml.prepare_dataset import Config

    if args.prepare_config.exists():
        config = Config.load(args.prepare_config)
        csv_path = config.root / config.scores_csv
        if not config.root.exists():
            report(FAIL, "dataset", f"{config.root} not found")
        elif not csv_path.exists():
            report(
                FAIL,
                "scores csv",
                f"{csv_path} not found; download HER2match_scores.csv from https://zenodo.org/records/15797050",
            )
        else:
            try:
                records = load_slides(
                    config.root, config.scores_csv, config.slide_path, config.split_mode, config.fractions, config.seed
                )
                summary = split_summary(records)
                parts = ", ".join(f"{s} {sum(v.values())}" for s, v in summary.items())
                report(OK, "dataset", f"{len(records)} slides in {config.root} ({parts})")
            except MetadataError as exc:
                report(FAIL, "dataset", str(exc))

        manifest = config.output_dir / "manifest.csv"
        if manifest.exists():
            stats = json.loads((config.output_dir / "stats.json").read_text(encoding="utf-8"))
            parts = ", ".join(f"{s} {v['patches']}" for s, v in stats["splits"].items())
            report(OK, "patches", f"{config.output_dir} ({parts})")
        else:
            report(WARN, "patches", f"{manifest} not found yet; run `python -m ml prepare`")
    else:
        report(WARN, "prepare config", f"{args.prepare_config} not found")

    if args.train_config.exists():
        from ml.train import TrainConfig

        try:
            tc = TrainConfig.load(args.train_config)
            report(OK, "train config", f"{tc.backbone}, {tc.epochs} epochs, batch {tc.batch_size}, device {tc.device}")
            if tc.pretrained:
                hub = Path(torch.hub.get_dir()) / "checkpoints"
                cached = any(hub.glob(f"{tc.backbone}*")) if hub.exists() else False
                report(OK if cached else WARN, "pretrained weights",
                       "cached" if cached else f"will be downloaded to {hub} on first run")
        except ValueError as exc:
            report(FAIL, "train config", str(exc))

    print("\nReady." if not failed else "\nNot ready: fix the FAIL lines above.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
