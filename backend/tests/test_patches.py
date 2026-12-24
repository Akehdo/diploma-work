from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from openslide import OpenSlide

from app.patches import (
    PatchingError,
    PatchSpec,
    choose_level,
    iter_batches,
    iter_patches,
    otsu_threshold,
    plan_patches,
    rasterize_polygon,
    rectangle_ring,
    roi_ring,
    tissue_mask,
)
from tests.conftest import write_pyramid_tiff, write_tiled_tiff

# 256 px patches at 0.5 mpp on a 0.25 mpp slide: 512 level-0 px per patch.
NO_TISSUE_FILTER = PatchSpec(patch_size=256, target_mpp=0.5, min_tissue_fraction=0)


@pytest.fixture
def slide(tmp_path: Path) -> OpenSlide:
    s = OpenSlide(str(write_pyramid_tiff(tmp_path / "pyramid.tif")))
    yield s
    s.close()


def coords(grid) -> set[tuple[int, int]]:
    return {(p.x, p.y) for p in grid.patches}


# --- level selection -------------------------------------------------------


@pytest.mark.parametrize(
    ("target", "level", "footprint", "read_size", "mpp"),
    [
        (0.25, 0, 256, 256, 0.25),  # native resolution
        (0.5, 1, 512, 256, 0.5),  # exactly level 1
        (1.0, 2, 1024, 256, 1.0),  # exactly level 2
        (0.75, 1, 768, 384, 0.75),  # between levels: read finer level 1, downscale
        (2.0, 2, 2048, 512, 2.0),  # coarser than the pyramid: last level, downscale
        (0.2, 0, 205, 205, 0.25 * 205 / 256),  # finer than the scan: level 0, upscale
    ],
)
def test_choose_level(slide, target, level, footprint, read_size, mpp) -> None:
    plan = choose_level(slide, PatchSpec(patch_size=256, target_mpp=target))
    assert slide.level_downsamples == (1.0, 2.0, 4.0)
    assert plan.level == level
    assert plan.footprint == footprint
    assert plan.read_size == read_size
    assert plan.mpp_x == pytest.approx(mpp)
    assert plan.mpp_y == pytest.approx(mpp)


def test_slide_without_mpp(tmp_path: Path) -> None:
    s = OpenSlide(str(write_tiled_tiff(tmp_path / "flat.tif")))
    with pytest.raises(PatchingError, match="no mpp"):
        choose_level(s, PatchSpec(target_mpp=0.5))
    plan = choose_level(s, PatchSpec(patch_size=128, target_mpp=None))
    assert (plan.level, plan.footprint, plan.mpp_x) == (0, 128, None)
    # Known scan resolution can be supplied by the caller.
    assert choose_level(s, PatchSpec(patch_size=128, target_mpp=0.5), base_mpp=0.25).footprint == 256


# --- grid over the ROI -----------------------------------------------------


def test_rectangle_grid_aligned(slide) -> None:
    grid = plan_patches(slide, rectangle_ring(100, 200, 2048, 1024), NO_TISSUE_FILTER)
    assert (grid.cols, grid.rows) == (4, 2)
    assert coords(grid) == {(100 + 512 * c, 200 + 512 * r) for c in range(4) for r in range(2)}
    assert all(p.roi_fraction == 1.0 and p.tissue_fraction is None for p in grid.patches)


def test_rectangle_partial_edge_patch_dropped(slide) -> None:
    # 2100 px wide: a 5th column is needed to cover the box, but only
    # (2200 - 2148) / 512 ~ 10 % of it lies inside the ROI.
    grid = plan_patches(slide, rectangle_ring(100, 200, 2100, 1024), NO_TISSUE_FILTER)
    assert grid.cols == 5
    assert len(grid) == 8
    assert max(p.x for p in grid.patches) == 100 + 3 * 512

    keep_all = PatchSpec(patch_size=256, target_mpp=0.5, min_tissue_fraction=0, min_roi_fraction=0.05)
    edge = [p for p in plan_patches(slide, rectangle_ring(100, 200, 2100, 1024), keep_all).patches if p.col == 4]
    assert len(edge) == 2
    assert edge[0].roi_fraction == pytest.approx(1 / 8)  # 1 of 8 sample columns


def test_rectangle_with_overlap(slide) -> None:
    spec = PatchSpec(patch_size=256, stride=128, target_mpp=0.5, min_tissue_fraction=0)
    grid = plan_patches(slide, rectangle_ring(0, 0, 2048, 1024), spec)
    assert grid.plan.step == 256
    assert (grid.cols, grid.rows) == (7, 3)
    assert len(grid) == 21


def test_small_roi_gives_one_patch(slide) -> None:
    grid = plan_patches(slide, rectangle_ring(1000, 1000, 300, 300), NO_TISSUE_FILTER)
    assert (grid.cols, grid.rows) == (1, 1)
    # 300 x 300 of a 512 x 512 patch is ~34 %: below the default 50 %.
    assert len(grid) == 0
    spec = PatchSpec(patch_size=256, target_mpp=0.5, min_tissue_fraction=0, min_roi_fraction=0.3)
    assert coords(plan_patches(slide, rectangle_ring(1000, 1000, 300, 300), spec)) == {(1000, 1000)}


def test_triangle_keeps_only_patches_inside(slide) -> None:
    # Right triangle over a 4 x 4 grid of 512 px patches. Patches with
    # col + row <= 2 are fully inside, col + row == 3 are cut by the diagonal.
    triangle = [(0, 0), (2048, 0), (0, 2048), (0, 0)]
    grid = plan_patches(slide, triangle, NO_TISSUE_FILTER)
    assert (grid.cols, grid.rows) == (4, 4)
    assert {(p.col, p.row) for p in grid.patches} == {
        (c, r) for c in range(4) for r in range(4) if c + r <= 2
    }

    loose = PatchSpec(patch_size=256, target_mpp=0.5, min_tissue_fraction=0, min_roi_fraction=0.4)
    cut = [p for p in plan_patches(slide, triangle, loose).patches if p.col + p.row == 3]
    assert len(cut) == 4
    # 28 of 64 sample points lie strictly below the diagonal.
    assert all(p.roi_fraction == pytest.approx(28 / 64) for p in cut)


def test_concave_polygon(slide) -> None:
    # L shape: three of the four 512 px quadrants of a 1024 px square.
    l_shape = [(0, 0), (1024, 0), (1024, 512), (512, 512), (512, 1024), (0, 1024), (0, 0)]
    grid = plan_patches(slide, l_shape, NO_TISSUE_FILTER)
    assert coords(grid) == {(0, 0), (512, 0), (0, 512)}


def test_roi_ring_from_stored_geometry(slide) -> None:
    geometry = {"type": "Polygon", "coordinates": [[[0, 0], [1024, 0], [1024, 1024], [0, 1024], [0, 0]]]}
    assert len(plan_patches(slide, roi_ring(geometry), NO_TISSUE_FILTER)) == 4
    with pytest.raises(PatchingError):
        roi_ring({"type": "Polygon", "coordinates": []})
    with pytest.raises(PatchingError):
        plan_patches(slide, [(0, 0), (10, 10)], NO_TISSUE_FILTER)


def test_rasterize_matches_point_in_polygon() -> None:
    ring = [(3.2, 1.0), (17.5, 4.1), (12.0, 15.3), (6.4, 9.9), (1.1, 13.7)]
    mask = rasterize_polygon(ring, 0, 0, 1.0, 20, 20)

    def inside(px: float, py: float) -> bool:
        hit = False
        for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
            if (y1 <= py) != (y2 <= py) and px < x1 + (py - y1) * (x2 - x1) / (y2 - y1):
                hit = not hit
        return hit

    expected = np.array([[inside(i + 0.5, j + 0.5) for i in range(20)] for j in range(20)])
    assert (mask == expected).all()


# --- tissue filter ---------------------------------------------------------


def test_otsu_separates_two_modes() -> None:
    values = np.concatenate([np.full(1000, 10), np.full(300, 160)]).astype(np.uint8)
    assert 10 <= otsu_threshold(values) < 160


def test_background_patches_are_dropped(tmp_path: Path) -> None:
    # Tissue only in the left half of the top 2048 rows.
    path = write_pyramid_tiff(tmp_path / "tissue.tif", tissue=[(0, 0, 2048, 2048)])
    with OpenSlide(str(path)) as s:
        mask = tissue_mask(s, thumbnail_size=512)
        assert mask.mask.shape == (384, 512)
        assert (mask.method, mask.threshold) == ("od", 0.02)

        spec = PatchSpec(patch_size=256, target_mpp=0.5)
        grid = plan_patches(s, rectangle_ring(0, 0, 4096, 3072), spec, tissue=mask)
        assert (grid.cols, grid.rows) == (8, 6)
        assert coords(grid) == {(512 * c, 512 * r) for c in range(4) for r in range(4)}
        assert all(p.tissue_fraction == pytest.approx(1.0) for p in grid.patches)
        assert grid.tissue_threshold == mask.threshold

        # The default spec computes the mask itself.
        assert len(plan_patches(s, rectangle_ring(0, 0, 4096, 3072), spec)) == 16


def test_pale_tissue_needs_optical_density(tmp_path: Path) -> None:
    # Faint hematoxylin-only tissue (as on HER2 0 slides) next to strong DAB.
    path = write_pyramid_tiff(tmp_path / "pale.tif", tissue=[(0, 0, 1024, 1024)], tissue_color=(205, 212, 232))
    with OpenSlide(str(path)) as s:
        roi = rectangle_ring(0, 0, 2048, 1024)
        od = plan_patches(s, roi, PatchSpec(patch_size=256, target_mpp=0.5))
        assert coords(od) == {(0, 0), (512, 0), (0, 512), (512, 512)}
        # Saturation of the pale stain (~30) is below a typical threshold.
        sat = PatchSpec(patch_size=256, target_mpp=0.5, tissue_method="saturation", tissue_threshold=40)
        assert len(plan_patches(s, roi, sat)) == 0
        auto = tissue_mask(s, 512, method="saturation")
        assert auto.method == "saturation" and auto.threshold >= 15
    with pytest.raises(PatchingError):
        PatchSpec(tissue_method="magic")


def test_tissue_share_threshold(tmp_path: Path) -> None:
    # A 256 px strip of tissue covers half of each 512 px patch in column 0.
    path = write_pyramid_tiff(tmp_path / "strip.tif", tissue=[(0, 0, 256, 3072)])
    with OpenSlide(str(path)) as s:
        roi = rectangle_ring(0, 0, 1024, 1024)
        half = plan_patches(s, roi, PatchSpec(patch_size=256, target_mpp=0.5, min_tissue_fraction=0.4))
        assert coords(half) == {(0, 0), (0, 512)}
        assert all(p.tissue_fraction == pytest.approx(0.5, abs=0.02) for p in half.patches)
        assert len(plan_patches(s, roi, PatchSpec(patch_size=256, target_mpp=0.5, min_tissue_fraction=0.6))) == 0


# --- reading ---------------------------------------------------------------


def test_batches_cover_all_patches(slide) -> None:
    grid = plan_patches(slide, rectangle_ring(0, 0, 2048, 1536), NO_TISSUE_FILTER)
    batches = list(iter_batches(slide, grid, batch_size=5))
    assert [len(refs) for refs, _ in batches] == [5, 5, 2]
    assert all(arr.shape == (len(refs), 256, 256, 3) and arr.dtype == np.uint8 for refs, arr in batches)
    assert [r for refs, _ in batches for r in refs] == grid.patches
    with pytest.raises(PatchingError):
        next(iter_batches(slide, grid, batch_size=0))


@pytest.mark.parametrize("target", [0.25, 0.5, 0.75, 1.0])
def test_patch_pixels_come_from_the_right_place(tmp_path: Path, target: float) -> None:
    path = write_pyramid_tiff(tmp_path / "gradient.tif", gradient=True)
    with OpenSlide(str(path)) as s:
        spec = PatchSpec(patch_size=128, target_mpp=target, min_tissue_fraction=0)
        grid = plan_patches(s, rectangle_ring(512, 512, 3072, 1024), spec)
        assert len(grid) > 0
        for ref, patch in iter_patches(s, grid):
            assert patch.shape == (128, 128, 3)
            centre_x = ref.x + grid.plan.footprint / 2
            assert patch[..., 0].mean() == pytest.approx(centre_x * 255 / 4096, abs=3)
            assert patch[..., 1].mean() == pytest.approx(250, abs=1)


def test_area_outside_slide_is_white(slide) -> None:
    spec = PatchSpec(patch_size=256, target_mpp=0.5, min_tissue_fraction=0, min_roi_fraction=0.1)
    # The ROI sticks out past the right edge of the 4096 px wide slide.
    grid = plan_patches(slide, rectangle_ring(3840, 0, 512, 512), spec)
    ref, patch = next(iter_patches(slide, grid))
    assert ref.x == 3840
    assert (patch[:, 200:] == 255).all()  # beyond x = 4096 at 2 level-0 px per pixel
    assert (patch[:, :120] == 250).all()


def test_metadata_reports_actual_mpp(slide) -> None:
    grid = plan_patches(slide, rectangle_ring(0, 0, 1536, 1536), PatchSpec(patch_size=256, target_mpp=0.75, min_tissue_fraction=0))
    meta = grid.metadata()
    assert meta["plan"]["mpp_x"] == pytest.approx(0.75)
    assert meta["plan"]["level"] == 1
    assert meta["patch_count"] == len(grid) == 4
