"""ROI-level HER2 score from per-patch predictions.

ASCO/CAP scores HER2 by the share of tumour cells with a given staining
pattern: 3+ when more than 10 % of the tumour shows complete intense
membranes, 2+ when more than 10 % shows at least weak-to-moderate complete
membranes, 1+ for faint incomplete staining in more than 10 %, 0 otherwise.

Here a patch stands in for a group of cells: each patch counts towards its
most likely class, and the score is the highest class k such that more than
`min_share` of the counted patches are class k or higher. Patches are counted
only where the tumour model says tumour (when there is one); without a
tumour model every tissue patch is counted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Which patches the score was computed on.
BASIS_TUMOR = "tumor"  # patches the tumour model called tumour
BASIS_ALL = "all"  # no tumour model: every tissue patch
BASIS_NO_TUMOR = "no_tumor"  # tumour model found no tumour: every tissue patch, flagged


@dataclass
class Her2Score:
    score: str
    # Share of counted patches per most likely class.
    class_shares: dict[str, float]
    # Mean class probabilities over the counted patches.
    probabilities: dict[str, float]
    counted: int
    basis: str


def threshold_score(shares: np.ndarray, classes: list[str], min_share: float) -> str:
    """Highest class whose cumulative share (this class or higher) exceeds min_share."""
    cumulative = np.cumsum(shares[::-1])[::-1]
    for k in range(len(classes) - 1, 0, -1):
        if cumulative[k] > min_share:
            return classes[k]
    return classes[0]


def score_roi(
    probs: np.ndarray,
    classes: list[str],
    tumor: np.ndarray | None = None,
    tumor_threshold: float = 0.5,
    min_share: float = 0.10,
) -> Her2Score:
    """`probs` is (patches, classes) in score order; `tumor` is P(tumour) per patch or None."""
    if len(probs) == 0:
        raise ValueError("No patches to score")
    if tumor is None:
        mask, basis = np.ones(len(probs), dtype=bool), BASIS_ALL
    else:
        mask = tumor >= tumor_threshold
        basis = BASIS_TUMOR
        if not mask.any():
            mask, basis = np.ones(len(probs), dtype=bool), BASIS_NO_TUMOR
    counted = probs[mask]
    shares = np.bincount(counted.argmax(axis=1), minlength=len(classes)) / len(counted)
    return Her2Score(
        score=threshold_score(shares, classes, min_share),
        class_shares={c: round(float(s), 4) for c, s in zip(classes, shares)},
        probabilities={c: round(float(p), 4) for c, p in zip(classes, counted.mean(axis=0))},
        counted=int(mask.sum()),
        basis=basis,
    )
