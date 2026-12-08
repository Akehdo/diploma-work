"""Reading an ROI as a stream of fixed-size patches for a model.

The work is split in two steps:

1. ``plan_patches`` lays a grid over the ROI bounding box (level-0 pixels),
   keeps the cells that are mostly inside the polygon and mostly tissue, and
   picks the OpenSlide level to read from. It touches only a small thumbnail,
   so its cost does not depend on the ROI size in pixels.
2. ``iter_patches`` / ``iter_batches`` read the kept cells one by one with
   ``read_region``. Only one patch (or one batch) is held in memory at a time.

All coordinates are level-0 pixels, the same space ROIs are stored in.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
import openslide
from openslide import OpenSlide
from PIL import Image

Point = tuple[float, float]

# A level is good enough if its downsample is within this ratio of the target.
_LEVEL_TOLERANCE = 1e-3

TISSUE_METHODS = ("od", "saturation")
# Max optical density over RGB above which a thumbnail pixel is tissue. Clean
# glass is ~0.005; pale hematoxylin on HER2match thumbnails is ~0.03-0.07.
DEFAULT_OD_THRESHOLD = 0.02


class PatchingError(ValueError):
    pass


@dataclass(frozen=True)
class PatchSpec:
    """How to cut an ROI into patches. Sizes are in output pixels."""

    patch_size: int = 256
    # Distance between neighbouring patches; defaults to patch_size (no overlap).
    stride: int | None = None
    # Microns per pixel of the output patches. None reads level 0 as is.
    target_mpp: float | None = 0.5
    # A patch is kept if at least this share of its area lies inside the ROI.
    min_roi_fraction: float = 0.5
    # ...and at least this share of it is tissue. 0 disables the tissue filter.
    min_tissue_fraction: float = 0.25
    # How tissue is told from glass on the thumbnail:
    # "od": optical density of the darkest channel above tissue_threshold
    #   (default 0.02). Keeps pale, hematoxylin-only tissue of HER2 0 / 1+
    #   slides, which saturation misses.
    # "saturation": HSV saturation above tissue_threshold (0-255); Otsu if None.
    tissue_method: str = "od"
    tissue_threshold: float | None = None
    # Saturation only: Otsu result is never taken below this, so a slide that
    # is almost all background does not turn faint noise into "tissue".
    min_tissue_threshold: float = 15.0
    # Longest side of the thumbnail used for the tissue mask.
    thumbnail_size: int = 2048
    # Samples per patch side used to measure the ROI share of a patch.
    mask_samples: int = 8

    def __post_init__(self) -> None:
        if self.patch_size <= 0:
            raise PatchingError("patch_size must be positive")
        if self.stride is not None and self.stride <= 0:
            raise PatchingError("stride must be positive")
        if self.target_mpp is not None and self.target_mpp <= 0:
            raise PatchingError("target_mpp must be positive")
        if self.mask_samples <= 0:
            raise PatchingError("mask_samples must be positive")
        if self.tissue_method not in TISSUE_METHODS:
            raise PatchingError(f"tissue_method must be one of {TISSUE_METHODS}")

    @property
    def effective_stride(self) -> int:
        return self.stride or self.patch_size


@dataclass(frozen=True)
class ReadPlan:
    """Where and how big to read so that a patch comes out at the target mpp."""

    level: int
    level_downsample: float
    # Side of one patch and distance between patches, in level-0 pixels.
    footprint: int
    step: int
    # Side of the square read from `level`; resized to patch_size afterwards.
    read_size: int
    patch_size: int
    # Actual microns per pixel of the output patch (None if the slide has no mpp).
    mpp_x: float | None
    mpp_y: float | None


@dataclass(frozen=True)
class PatchRef:
    col: int
    row: int
    # Top-left corner in level-0 pixels.
    x: int
    y: int
    roi_fraction: float
    tissue_fraction: float | None


@dataclass
class PatchGrid:
    """Kept patches of one ROI plus everything needed to read or map them back."""

    plan: ReadPlan
    origin_x: int
    origin_y: int
    cols: int
    rows: int
    patches: list[PatchRef] = field(default_factory=list)
    tissue_threshold: float | None = None

    def __len__(self) -> int:
        return len(self.patches)

    def metadata(self) -> dict:
        """JSON-friendly description of the grid, without the patch list."""
        return {
            "plan": asdict(self.plan),
            "origin_x": self.origin_x,
            "origin_y": self.origin_y,
            "cols": self.cols,
            "rows": self.rows,
            "patch_count": len(self.patches),
            "tissue_threshold": self.tissue_threshold,
        }


@dataclass(frozen=True)
class TissueMask:
    """Boolean tissue mask over the slide bounds at thumbnail resolution."""

    mask: np.ndarray
    origin_x: int
    origin_y: int
    # Level-0 pixels per mask pixel.
    downsample_x: float
    downsample_y: float
    threshold: float
    method: str = "od"

    def fraction(self, x: int, y: int, size: int) -> float:
        """Share of tissue in the level-0 square (x, y, size)."""
        h, w = self.mask.shape
        x0 = int(math.floor((x - self.origin_x) / self.downsample_x))
        y0 = int(math.floor((y - self.origin_y) / self.downsample_y))
        x1 = max(x0 + 1, int(math.ceil((x + size - self.origin_x) / self.downsample_x)))
        y1 = max(y0 + 1, int(math.ceil((y + size - self.origin_y) / self.downsample_y)))
        total = (x1 - x0) * (y1 - y0)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        # Pixels outside the slide bounds count as background.
        return float(self.mask[y0:y1, x0:x1].sum()) / total


# ---------------------------------------------------------------------------
# ROI geometry


def roi_ring(geometry: dict) -> list[Point]:
    """Exterior ring of a stored ROI geometry ({"type": "Polygon", ...})."""
    try:
        ring = geometry["coordinates"][0]
    except (KeyError, IndexError, TypeError) as exc:
        raise PatchingError("ROI geometry has no exterior ring") from exc
    return [(float(x), float(y)) for x, y in ring]


def rectangle_ring(x: float, y: float, width: float, height: float) -> list[Point]:
    return [(x, y), (x + width, y), (x + width, y + height), (x, y + height), (x, y)]


def _open_ring(ring: Sequence[Point]) -> np.ndarray:
    pts = np.asarray(ring, dtype=np.float64)
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 3:
        raise PatchingError("ROI polygon needs at least three distinct points")
    return pts


def rasterize_polygon(
    ring: Sequence[Point], x0: float, y0: float, cell: float, nx: int, ny: int
) -> np.ndarray:
    """Boolean (ny, nx) grid: True where the cell centre lies inside the polygon.

    Scanline fill with the even-odd rule: cost is rows x edges + cells, so it
    stays cheap for big ROIs and polygons with many vertices.
    """
    pts = _open_ring(ring)
    xa, ya = pts[:, 0], pts[:, 1]
    xb, yb = np.roll(xa, -1), np.roll(ya, -1)
    mask = np.zeros((ny, nx), dtype=bool)
    for j in range(ny):
        yc = y0 + (j + 0.5) * cell
        # Half-open rule so a vertex exactly on the scanline is counted once.
        crossing = (ya <= yc) != (yb <= yc)
        if not crossing.any():
            continue
        xs = xa[crossing] + (yc - ya[crossing]) * (xb[crossing] - xa[crossing]) / (
            yb[crossing] - ya[crossing]
        )
        xs.sort()
        for left, right in zip(xs[0::2], xs[1::2]):
            # Cells whose centre x0 + (i + 0.5) * cell is in [left, right).
            i0 = max(int(math.ceil((left - x0) / cell - 0.5)), 0)
            i1 = min(int(math.ceil((right - x0) / cell - 0.5)), nx)
            if i1 > i0:
                mask[j, i0:i1] = True
    return mask


def _block_sums(mask: np.ndarray, starts_y: np.ndarray, starts_x: np.ndarray, k: int) -> np.ndarray:
    """Sum of mask over k x k blocks starting at every (starts_y, starts_x) pair."""
    integral = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.int64)
    integral[1:, 1:] = mask.cumsum(0).cumsum(1)
    ys = starts_y[:, None]
    xs = starts_x[None, :]
    return integral[ys + k, xs + k] - integral[ys, xs + k] - integral[ys + k, xs] + integral[ys, xs]


# ---------------------------------------------------------------------------
# Level selection


def slide_mpp(slide: OpenSlide) -> tuple[float | None, float | None]:
    props = slide.properties

    def parse(name: str) -> float | None:
        try:
            value = float(props[name])
        except (KeyError, ValueError):
            return None
        return value if value > 0 else None

    mpp_x = parse(openslide.PROPERTY_NAME_MPP_X)
    mpp_y = parse(openslide.PROPERTY_NAME_MPP_Y)
    if mpp_x is None and mpp_y is not None:
        mpp_x = mpp_y
    if mpp_y is None and mpp_x is not None:
        mpp_y = mpp_x
    return mpp_x, mpp_y


def choose_level(
    slide: OpenSlide, spec: PatchSpec, base_mpp: float | None = None
) -> ReadPlan:
    """Pick the coarsest level that still has at least the target resolution.

    Reading a slightly finer level and downscaling keeps detail; when the
    target is finer than the scan (e.g. 0.25 mpp on a 0.5 mpp slide) level 0 is
    read and upscaled.
    """
    mpp_x, mpp_y = slide_mpp(slide)
    if base_mpp is not None:
        mpp_x = mpp_y = base_mpp

    if spec.target_mpp is None:
        scale = 1.0
    elif mpp_x is None:
        raise PatchingError(
            "Slide has no mpp in its metadata; pass base_mpp or use target_mpp=None"
        )
    else:
        scale = spec.target_mpp / mpp_x

    footprint = max(1, round(spec.patch_size * scale))
    step = max(1, round(spec.effective_stride * scale))

    level = 0
    for i, downsample in enumerate(slide.level_downsamples):
        if downsample <= scale * (1 + _LEVEL_TOLERANCE):
            level = i
    level_downsample = float(slide.level_downsamples[level])
    read_size = max(1, round(footprint / level_downsample))

    factor = footprint / spec.patch_size
    return ReadPlan(
        level=level,
        level_downsample=level_downsample,
        footprint=footprint,
        step=step,
        read_size=read_size,
        patch_size=spec.patch_size,
        mpp_x=mpp_x * factor if mpp_x is not None else None,
        mpp_y=mpp_y * factor if mpp_y is not None else None,
    )


# ---------------------------------------------------------------------------
# Tissue detection


def otsu_threshold(values: np.ndarray) -> float:
    """Otsu threshold for uint8 data: pixels > threshold are the upper class."""
    hist = np.bincount(values.ravel().astype(np.uint8), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0.0
    levels = np.arange(256, dtype=np.float64)
    weight_low = np.cumsum(hist)
    weight_high = total - weight_low
    cum_mean = np.cumsum(hist * levels)
    mean_low = np.divide(cum_mean, weight_low, out=np.zeros(256), where=weight_low > 0)
    mean_high = np.divide(
        cum_mean[-1] - cum_mean, weight_high, out=np.zeros(256), where=weight_high > 0
    )
    between = weight_low * weight_high * (mean_low - mean_high) ** 2
    return float(np.argmax(between))


def slide_bounds(slide: OpenSlide) -> tuple[int, int, int, int]:
    """Scanned area in level-0 pixels (MRXS slides have a large empty margin)."""
    props = slide.properties
    width, height = slide.dimensions
    try:
        x = int(props[openslide.PROPERTY_NAME_BOUNDS_X])
        y = int(props[openslide.PROPERTY_NAME_BOUNDS_Y])
        w = int(props[openslide.PROPERTY_NAME_BOUNDS_WIDTH])
        h = int(props[openslide.PROPERTY_NAME_BOUNDS_HEIGHT])
    except (KeyError, ValueError):
        return 0, 0, width, height
    return x, y, w, h


def _flatten(image: Image.Image) -> Image.Image:
    """RGBA from read_region -> RGB on white; unscanned areas are transparent."""
    if image.mode == "RGB":
        return image
    rgba = image.convert("RGBA")
    background = Image.new("RGB", rgba.size, (255, 255, 255))
    background.paste(rgba, mask=rgba.getchannel("A"))
    return background


def tissue_mask(
    slide: OpenSlide,
    thumbnail_size: int = 2048,
    threshold: float | None = None,
    min_threshold: float = 15.0,
    method: str = "od",
) -> TissueMask:
    """Tissue mask on a thumbnail of the scanned area of the slide.

    ``od`` (default): a pixel is tissue if any channel absorbs light, i.e.
    max over RGB of -log10(I / 256) is above ``threshold``. Glass is near
    white, so this keeps faint counterstained tissue.

    ``saturation``: HSV saturation above ``threshold``, picked by Otsu when
    None. Good for strongly stained slides, but drops pale tissue.
    """
    if method not in TISSUE_METHODS:
        raise PatchingError(f"tissue method must be one of {TISSUE_METHODS}")
    bx, by, bw, bh = slide_bounds(slide)
    wanted = max(bw, bh) / thumbnail_size
    level = slide.get_best_level_for_downsample(max(wanted, 1.0))
    downsample = slide.level_downsamples[level]
    region = slide.read_region(
        (bx, by), level, (max(1, round(bw / downsample)), max(1, round(bh / downsample)))
    )
    image = _flatten(region)
    if max(image.size) > thumbnail_size:
        image.thumbnail((thumbnail_size, thumbnail_size), Image.Resampling.BILINEAR)

    if method == "od":
        rgb = np.asarray(image, dtype=np.float32)
        density = -np.log10((rgb.min(axis=-1) + 1.0) / 256.0)
        if threshold is None:
            threshold = DEFAULT_OD_THRESHOLD
        mask = density > threshold
    else:
        saturation = np.asarray(image.convert("HSV"))[..., 1]
        if threshold is None:
            threshold = max(otsu_threshold(saturation), min_threshold)
        mask = saturation > threshold
    return TissueMask(
        mask=mask,
        origin_x=bx,
        origin_y=by,
        downsample_x=bw / image.width,
        downsample_y=bh / image.height,
        threshold=float(threshold),
        method=method,
    )


# ---------------------------------------------------------------------------
# Planning and reading


def plan_patches(
    slide: OpenSlide,
    ring: Sequence[Point],
    spec: PatchSpec | None = None,
    *,
    base_mpp: float | None = None,
    tissue: TissueMask | None = None,
) -> PatchGrid:
    """Grid of patches covering the ROI that pass the ROI and tissue filters.

    The grid starts at the top-left corner of the ROI bounding box and extends
    until it covers the whole box. Pass a precomputed ``tissue`` mask to reuse
    it across several ROIs of the same slide.
    """
    spec = spec or PatchSpec()
    plan = choose_level(slide, spec, base_mpp)
    pts = _open_ring(ring)

    origin_x = int(math.floor(pts[:, 0].min()))
    origin_y = int(math.floor(pts[:, 1].min()))
    extent_x = pts[:, 0].max() - origin_x
    extent_y = pts[:, 1].max() - origin_y
    cols = max(1, math.ceil((extent_x - plan.footprint) / plan.step) + 1)
    rows = max(1, math.ceil((extent_y - plan.footprint) / plan.step) + 1)

    # ROI share per patch: sample k x k points per patch on a shared lattice.
    k = spec.mask_samples
    cell = plan.footprint / k
    offsets_x = np.round(np.arange(cols) * plan.step / cell).astype(np.int64)
    offsets_y = np.round(np.arange(rows) * plan.step / cell).astype(np.int64)
    nx = int(offsets_x[-1]) + k
    ny = int(offsets_y[-1]) + k
    inside = rasterize_polygon(pts, origin_x, origin_y, cell, nx, ny)
    roi_fraction = _block_sums(inside, offsets_y, offsets_x, k) / (k * k)

    if spec.min_tissue_fraction <= 0:
        tissue = None
    elif tissue is None:
        tissue = tissue_mask(
            slide,
            spec.thumbnail_size,
            spec.tissue_threshold,
            spec.min_tissue_threshold,
            spec.tissue_method,
        )

    grid = PatchGrid(
        plan=plan,
        origin_x=origin_x,
        origin_y=origin_y,
        cols=cols,
        rows=rows,
        tissue_threshold=tissue.threshold if tissue is not None else None,
    )
    for row in range(rows):
        for col in range(cols):
            share = float(roi_fraction[row, col])
            if share < spec.min_roi_fraction or share == 0.0:
                continue
            x = origin_x + col * plan.step
            y = origin_y + row * plan.step
            tissue_share = tissue.fraction(x, y, plan.footprint) if tissue is not None else None
            if tissue_share is not None and tissue_share < spec.min_tissue_fraction:
                continue
            grid.patches.append(PatchRef(col, row, x, y, share, tissue_share))
    return grid


def read_patch(slide: OpenSlide, plan: ReadPlan, ref: PatchRef) -> np.ndarray:
    """One patch as uint8 RGB array of shape (patch_size, patch_size, 3)."""
    region = slide.read_region((ref.x, ref.y), plan.level, (plan.read_size, plan.read_size))
    image = _flatten(region)
    if plan.read_size != plan.patch_size:
        image = image.resize((plan.patch_size, plan.patch_size), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.uint8)


def iter_patches(slide: OpenSlide, grid: PatchGrid) -> Iterator[tuple[PatchRef, np.ndarray]]:
    for ref in grid.patches:
        yield ref, read_patch(slide, grid.plan, ref)


def iter_batches(
    slide: OpenSlide, grid: PatchGrid, batch_size: int = 32
) -> Iterator[tuple[list[PatchRef], np.ndarray]]:
    """Batches of (refs, array of shape (n, patch_size, patch_size, 3))."""
    if batch_size <= 0:
        raise PatchingError("batch_size must be positive")
    size = grid.plan.patch_size
    for start in range(0, len(grid.patches), batch_size):
        refs = grid.patches[start : start + batch_size]
        batch = np.empty((len(refs), size, size, 3), dtype=np.uint8)
        for i, ref in enumerate(refs):
            batch[i] = read_patch(slide, grid.plan, ref)
        yield refs, batch
