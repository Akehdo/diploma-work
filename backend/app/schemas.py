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


class RoiIn(BaseModel):
    name: str = ""
    kind: Literal["rectangle", "polygon"]
    geometry: Geometry


class RoiOut(BaseModel):
    id: str
    slide_id: str
    name: str
    kind: str
    geometry: Geometry
    version: int
    bbox: tuple[float, float, float, float]
    area_px: float
    area_um2: float | None
    created_at: datetime
    updated_at: datetime
