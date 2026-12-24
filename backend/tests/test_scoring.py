"""ROI-level HER2 score by the share rule."""

from __future__ import annotations

import numpy as np
import pytest

from ml.scoring import BASIS_ALL, BASIS_NO_TUMOR, BASIS_TUMOR, score_roi, threshold_score

CLASSES = ["0", "1+", "2+", "3+"]


def onehot(labels: list[int]) -> np.ndarray:
    probs = np.full((len(labels), 4), 0.02)
    probs[np.arange(len(labels)), labels] = 0.94
    return probs


@pytest.mark.parametrize(
    ("shares", "expected"),
    [
        ([1.0, 0.0, 0.0, 0.0], "0"),
        ([0.9, 0.1, 0.0, 0.0], "0"),  # exactly 10 % is not more than 10 %
        ([0.85, 0.15, 0.0, 0.0], "1+"),
        ([0.7, 0.2, 0.0, 0.1], "1+"),  # 3+ in 10 %: not enough for 3+ ...
        ([0.7, 0.18, 0.06, 0.06], "2+"),  # ... but 2+ or higher in 12 %
        ([0.8, 0.0, 0.0, 0.2], "3+"),
    ],
)
def test_threshold_score(shares: list[float], expected: str) -> None:
    assert threshold_score(np.array(shares), CLASSES, 0.10) == expected


def test_minority_3plus_wins_over_majority_0() -> None:
    # 80 % of the tumour unstained, 20 % strongly positive: 3+, although the
    # mean probability is highest for 0.
    result = score_roi(onehot([0] * 8 + [3] * 2), CLASSES)
    assert result.score == "3+"
    assert max(result.probabilities, key=result.probabilities.get) == "0"
    assert result.class_shares == {"0": 0.8, "1+": 0.0, "2+": 0.0, "3+": 0.2}
    assert (result.counted, result.basis) == (10, BASIS_ALL)


def test_only_tumour_patches_count() -> None:
    # Stroma is 3+-looking noise; the tumour patches are 1+.
    probs = onehot([3, 3, 3, 1, 1, 1, 0, 0])
    tumor = np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.7, 0.95, 0.6])
    result = score_roi(probs, CLASSES, tumor)
    assert (result.score, result.counted, result.basis) == ("1+", 5, BASIS_TUMOR)
    assert result.class_shares["3+"] == 0.0


def test_no_tumour_falls_back_to_all_patches_and_says_so() -> None:
    result = score_roi(onehot([0, 2, 2]), CLASSES, np.array([0.1, 0.2, 0.3]))
    assert (result.score, result.counted, result.basis) == ("2+", 3, BASIS_NO_TUMOR)


def test_empty_roi_is_an_error() -> None:
    with pytest.raises(ValueError):
        score_roi(np.zeros((0, 4)), CLASSES)
