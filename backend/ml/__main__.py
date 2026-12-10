"""Entry point: ``python -m ml <command> [options]`` from the backend directory.

Commands:
    check      GPU, libraries, dataset and patches
    prepare    cut slides into labelled patches (ml.prepare_dataset)
    prepare-annotations  cut tumour / non-tumour regions into patches (ml.prepare_annotations)
    train      train the HER2 classifier (ml.train)
    evaluate   evaluate a run (ml.evaluate)
    worker     run queued analysis jobs from the API (ml.worker)
    mock       write a small fake HER2match (ml.mock_dataset)
"""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "check": "ml.check_env",
    "prepare": "ml.prepare_dataset",
    "prepare-annotations": "ml.prepare_annotations",
    "train": "ml.train",
    "evaluate": "ml.evaluate",
    "worker": "ml.worker",
    "mock": "ml.mock_dataset",
}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    module = importlib.import_module(COMMANDS[argv[0]])
    return module.main(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
