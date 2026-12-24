"""Entry point: ``python -m ml <command> [options]`` from the backend directory.

Commands:
    check      GPU, libraries, dataset and patches
    prepare    cut slides into labelled patches (ml.prepare_dataset)
    prepare-nabi  HER2-IHC-40x tiles into labelled patches (ml.prepare_nabi)
    prepare-adel  ADEL slide tiles into labelled patches (ml.prepare_adel)
    prepare-tum  TUM-HER2-TwoScans tiles into labelled patches (ml.prepare_tum)
    merge-patches  train on several prepared datasets (ml.merge_patches)
    prepare-bcdata  BCData Ki-67 images and nucleus points (ml.prepare_bcdata)
    train-nuclei  train the nucleus detector for Ki-67 / ER / PR (ml.nuclei)
    allred-eval  ER / PR Allred score with the nucleus detector on the Ternopil fields (ml.allred)
    nuclei-ink colours of clean Ki-67 / ER / PR staining, to leave out surgical ink (ml.nuclei_ink)
    mil        slide-level HER2 score by attention over patch features (ml.mil)
    mil-search compare encoders and training variants of the slide-level model (ml.mil_search)
    mil-labs   choose the encoder on slides of two labs, test it once (ml.mil_labs)
    prepare-annotations  cut tumour / non-tumour regions into patches (ml.prepare_annotations)
    train      train the HER2 classifier (ml.train)
    evaluate   evaluate a run (ml.evaluate)
    external   score slides of another dataset with a run (ml.external)
    worker     run queued analysis jobs from the API (ml.worker)
    mock       write a small fake HER2match (ml.mock_dataset)
"""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "check": "ml.check_env",
    "prepare": "ml.prepare_dataset",
    "prepare-nabi": "ml.prepare_nabi",
    "prepare-adel": "ml.prepare_adel",
    "prepare-tum": "ml.prepare_tum",
    "merge-patches": "ml.merge_patches",
    "prepare-bcdata": "ml.prepare_bcdata",
    "train-nuclei": "ml.nuclei",
    "allred-eval": "ml.allred",
    "nuclei-ink": "ml.nuclei_ink",
    "mil": "ml.mil",
    "mil-search": "ml.mil_search",
    "mil-labs": "ml.mil_labs",
    "prepare-annotations": "ml.prepare_annotations",
    "train": "ml.train",
    "evaluate": "ml.evaluate",
    "external": "ml.external",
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
