"""ER / PR Allred scoring: stain separation, intensity grades and the score itself."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ml.allred import (
    DAB_THRESHOLDS,
    INTENSITY_CLASSES,
    WhitePoint,
    allred,
    dab_of_nuclei,
    disc_means,
    estimate_background,
    intensity_class,
    nucleus_density,
    proportion_score,
    stain_rgb,
)


def test_thresholds_are_the_ihc_profiler_zones() -> None:
    # Zones 181-255 negative, 121-180 weak, 61-120 moderate, 0-60 strong on the 8-bit DAB image.
    assert DAB_THRESHOLDS == pytest.approx((math.log10(255 / 181), math.log10(255 / 121), math.log10(255 / 61)), abs=1e-3)
    assert DAB_THRESHOLDS == pytest.approx((0.149, 0.324, 0.621), abs=1e-3)


@pytest.mark.parametrize(
    "percent, ps",
    [(0, 0), (0.5, 1), (1, 2), (10, 2), (11, 3), (33, 3), (34, 4), (66, 4), (67, 5), (100, 5)],
)
def test_proportion_score(percent: float, ps: int) -> None:
    assert proportion_score(percent / 100) == ps


def test_intensity_class() -> None:
    assert intensity_class(np.array([0.0, 0.1, 0.2, 0.4, 0.7, 1.5])).tolist() == [0, 0, 1, 2, 3, 3]


def densities(*colors: tuple) -> np.ndarray:
    """Mean optical density of one uniform nucleus per colour."""
    image = np.zeros((9, 9 * len(colors), 3), np.uint8)
    for k, color in enumerate(colors):
        image[:, 9 * k : 9 * k + 9] = color
    return nucleus_density(image, np.array([[9 * k + 4, 4] for k in range(len(colors))]), 2.0)


def test_dab_of_nuclei_separates_the_stains() -> None:
    dab = dab_of_nuclei(densities(stain_rgb(dab=0.5), stain_rgb(hematoxylin=0.8), (255, 255, 255), stain_rgb(0.6, 0.3)))
    assert dab == pytest.approx([0.5, 0, 0, 0.3], abs=0.03)


def test_blue_black_nuclei_are_positive() -> None:
    # Median dark nucleus of a Ki-67 field of the Ternopil dataset, on its white point: the
    # deconvolution gives most of it to haematoxylin, but haematoxylin alone is never that dark.
    white = (235, 230, 222)
    density = densities((38, 11, 63), stain_rgb(hematoxylin=0.8))
    dab = dab_of_nuclei(density, white)
    assert dab[0] > DAB_THRESHOLDS[2]
    assert dab[1] < DAB_THRESHOLDS[0]


def test_white_point_removes_a_colour_cast() -> None:
    tint = np.array([255, 240, 200], dtype=np.float32)
    colors = [stain_rgb(dab=0.4), stain_rgb(hematoxylin=0.7)]
    density = densities(*[np.round(np.array(c) * tint / 255) for c in colors])
    assert dab_of_nuclei(density)[1] > 0.1  # the cast alone reads as weak DAB
    assert dab_of_nuclei(density, tuple(tint)) == pytest.approx([0.4, 0.0], abs=0.03)


def test_white_point_over_patches_matches_one_image() -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(20, 180, (80, 80, 3), dtype=np.uint8)
    image[:8] = rng.integers(225, 240, (8, 80, 3), dtype=np.uint8)
    white = WhitePoint()
    for part in np.split(image, 4):
        white.add(part)
    assert white.estimate() == pytest.approx(estimate_background(image), abs=0.5)
    assert WhitePoint().estimate() == (255.0, 255.0, 255.0)


def test_disc_means() -> None:
    image = np.zeros((20, 20), np.float32)
    image[8:13, 8:13] = 1.0
    values = disc_means(image, np.array([[10, 10], [0, 0], [19, 19]]), 2.0)
    assert values[0] == pytest.approx(1.0)
    assert values[1] == 0 and values[2] == 0
    assert disc_means(image, np.zeros((0, 2)), 2.0).shape == (0,)


def test_allred() -> None:
    # 2 negative, weak, moderate x2, strong: 4 / 6 = 67 % -> PS 5; median positive 0.5 -> moderate.
    result = allred(np.array([0.05, 0.1, 0.2, 0.4, 0.5, 0.9]))
    assert result["nuclei"] == dict(zip(INTENSITY_CLASSES, [2, 1, 2, 1]))
    assert result["index"] == pytest.approx(4 / 6, abs=1e-3)
    a = result["allred"]
    assert (a["proportion_score"], a["intensity_score"], a["total"], a["status"]) == (5, 2, 7, "positive")
    # One strong nucleus in 200 is below 1 %: taken as none.
    a = allred(np.r_[np.zeros(199), 0.9])["allred"]
    assert (a["proportion_score"], a["intensity_score"], a["total"], a["status"]) == (0, 0, 0, "negative")
    a = allred(np.r_[np.zeros(98), 0.2, 0.2])["allred"]
    assert (a["proportion_score"], a["intensity_score"], a["total"], a["status"]) == (2, 1, 3, "positive")
    a = allred(np.zeros(10))["allred"]
    assert (a["total"], a["status"], a["median_dab"]) == (0, "negative", 0.0)
    with pytest.raises(ValueError):
        allred(np.zeros(0))
