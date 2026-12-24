from __future__ import annotations

import numpy as np
import pytest

from ml.metrics import (
    accuracy,
    confusion_matrix,
    format_confusion,
    macro_f1,
    quadratic_weighted_kappa,
    summarize,
)


def test_confusion_and_accuracy() -> None:
    m = confusion_matrix([0, 1, 2, 3, 3], [0, 1, 1, 3, 2], 4)
    assert m.tolist() == [[1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1]]
    assert accuracy(m) == pytest.approx(0.6)


def test_macro_f1() -> None:
    m = confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1], 4)
    # class 0: p=1, r=.5 -> f1=2/3; class 1: p=2/3, r=1 -> f1=.8; classes 2, 3 absent.
    assert macro_f1(m) == pytest.approx((2 / 3 + 0.8) / 2)
    assert macro_f1(np.zeros((4, 4), dtype=int)) == 0.0


def test_qwk_known_values() -> None:
    perfect = confusion_matrix([0, 1, 2, 3], [0, 1, 2, 3], 4)
    assert quadratic_weighted_kappa(perfect) == pytest.approx(1.0)
    reversed_ = confusion_matrix([0, 1, 2, 3], [3, 2, 1, 0], 4)
    assert quadratic_weighted_kappa(reversed_) == pytest.approx(-1.0)
    # Off by one is punished less than off by three.
    near = quadratic_weighted_kappa(confusion_matrix([0, 1, 2, 3], [1, 1, 2, 3], 4))
    far = quadratic_weighted_kappa(confusion_matrix([0, 1, 2, 3], [3, 1, 2, 3], 4))
    assert 1.0 > near > far
    # By hand: five errors of one step -> observed sum of (t - p)^2 = 5. Row sums
    # (2, 3, 3, 2) and column sums (2, 2, 4, 2) give an expected sum of 210 / 10 = 21.
    y_true = [0, 0, 1, 1, 2, 2, 3, 3, 1, 2]
    y_pred = [0, 1, 1, 2, 2, 3, 3, 2, 0, 2]
    assert quadratic_weighted_kappa(confusion_matrix(y_true, y_pred, 4)) == pytest.approx(1 - 5 / 21)


def test_summary_and_format() -> None:
    s = summarize([0, 1, 2, 3], [0, 1, 2, 2], ["0", "1+", "2+", "3+"])
    assert s["n"] == 4 and s["accuracy"] == 0.75
    text = format_confusion(s["confusion_matrix"], s["classes"])
    assert text.splitlines()[0].startswith("true\\pred")
    assert len(text.splitlines()) == 5
