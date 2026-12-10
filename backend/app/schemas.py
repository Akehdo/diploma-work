"""API request/response models."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Point = tuple[float, float]


class SlideOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    original_filename: str
    source: Literal["upload", "library"]
    size_bytes: int
    vendor: str
    width: int
    height: int
    level_count: int
    mpp_x: float | None
    mpp_y: float | None
    objective_power: float | None
    viewer_offset_x: int
    viewer_offset_y: int
    viewer_width: int
    viewer_height: int
    created_at: datetime
    roi_count: int = 0


class LibraryImport(BaseModel):
    path: str = Field(description="Slide path relative to the library directory")
    name: str | None = None


class LibraryEntry(BaseModel):
    path: str
    registered: bool


class Geometry(BaseModel):
    """Polygon exterior ring in level-0 pixel coordinates."""

    type: Literal["Polygon"] = "Polygon"
    coordinates: list[list[Point]]

    @field_validator("coordinates")
    @classmethod
    def _single_closed_ring(cls, rings: list[list[Point]]) -> list[list[Point]]:
        if len(rings) != 1:
            raise ValueError("exactly one exterior ring is supported")
        ring = list(rings[0])
        if len(ring) > 1 and ring[0] == ring[-1]:
            ring = ring[:-1]
        if len(set(ring)) < 3:
            raise ValueError("a polygon needs at least 3 distinct points")
        return [ring + [ring[0]]]


RoiLabel = Literal["analysis", "tumor", "non_tumor"]
RoiReview = Literal["draft", "verified"]


class RoiIn(BaseModel):
    name: str = ""
    kind: Literal["rectangle", "polygon"]
    geometry: Geometry
    # Omitted on update = unchanged; on create the defaults are
    # "analysis", "verified" and no author.
    label: RoiLabel | None = None
    review: RoiReview | None = None
    author: str | None = Field(None, max_length=64)


class RoiOut(BaseModel):
    id: str
    slide_id: str
    name: str
    kind: str
    geometry: Geometry
    version: int
    label: str
    review: str
    author: str
    bbox: tuple[float, float, float, float]
    area_px: float
    area_um2: float | None
    created_at: datetime
    updated_at: datetime


class AnalysisIn(BaseModel):
    kind: Literal["her2"] = "her2"


class AnalysisResultOut(BaseModel):
    model_version: str
    score: str
    probabilities: dict[str, float] = Field(description="mean class probabilities over the counted patches")
    patch_count: int = Field(description="tissue patches in the ROI")
    basis: Literal["tumor", "all", "no_tumor"] | None = Field(
        None,
        description="patches the score was computed on: tumour patches; all tissue (no tumour model); "
        "all tissue because the tumour model found none. None for results scored by the mean probability",
    )
    min_share: float | None = Field(None, description="the score is the highest class held by more than this share")
    class_shares: dict[str, float] | None = Field(None, description="share of counted patches per predicted class")
    counted_patches: int | None = None
    tumor_patches: int | None = None
    tumor_model_version: str | None = None


class AnalysisOut(BaseModel):
    id: str
    slide_id: str
    roi_id: str | None
    roi_name: str
    roi_version: int
    kind: str
    status: Literal["queued", "running", "succeeded", "failed", "canceled"]
    cancel_requested: bool
    patches_total: int | None
    patches_done: int
    progress: float | None = Field(description="0..1 once the patch count is known")
    model_version: str | None
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    result: AnalysisResultOut | None = None


class HeatmapOut(BaseModel):
    """Per-patch class probabilities on a grid in level-0 pixels.

    Patch (col, row) covers [origin_x + col * step, + footprint) x
    [origin_y + row * step, + footprint). Viewer coordinates are level-0
    coordinates minus viewer_offset_x/y of the slide.
    """

    classes: list[str]
    origin_x: int
    origin_y: int
    step: int
    footprint: int
    cols: int
    rows: int
    mpp: float | None
    viewer_offset_x: int
    viewer_offset_y: int
    cells: list[list[float]] = Field(description="[col, row, p_class0, p_class1, ...]")
    tumor: list[float] | None = Field(None, description="P(tumour) per cell, in the order of cells")
    tumor_threshold: float | None = None
