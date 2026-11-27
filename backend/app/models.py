"""ORM models. All ROI geometry is stored in level-0 pixel coordinates of the WSI."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, BigInteger, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


def _uuid() -> str:
    return uuid.uuid4().hex


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Slide(Base):
    __tablename__ = "slides"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(255))
    original_filename: Mapped[str] = mapped_column(String(255))
    # "upload": files live in storage and are owned by the app.
    # "library": file registered in place from the library directory.
    source: Mapped[str] = mapped_column(String(16))
    file_path: Mapped[str] = mapped_column(String(1024), unique=True)
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0)

    vendor: Mapped[str] = mapped_column(String(64))
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    level_count: Mapped[int] = mapped_column(Integer)
    mpp_x: Mapped[float | None] = mapped_column(Float, nullable=True)
    mpp_y: Mapped[float | None] = mapped_column(Float, nullable=True)
    objective_power: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Deep Zoom image covers only the slide bounds (limit_bounds=True):
    # level0_x = viewer_x + viewer_offset_x.
    viewer_offset_x: Mapped[int] = mapped_column(Integer, default=0)
    viewer_offset_y: Mapped[int] = mapped_column(Integer, default=0)
    viewer_width: Mapped[int] = mapped_column(Integer)
    viewer_height: Mapped[int] = mapped_column(Integer)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    rois: Mapped[list[Roi]] = relationship(
        back_populates="slide", cascade="all, delete-orphan", order_by="Roi.created_at"
    )


class Roi(Base):
    __tablename__ = "rois"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    slide_id: Mapped[str] = mapped_column(ForeignKey("slides.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(255), default="")
    kind: Mapped[str] = mapped_column(String(16))  # rectangle | polygon
    # GeoJSON-like {"type": "Polygon", "coordinates": [[[x, y], ...]]}, level-0 px,
    # exterior ring only, closed (first point repeated at the end).
    geometry: Mapped[dict] = mapped_column(JSON)
    version: Mapped[int] = mapped_column(Integer, default=1)

    min_x: Mapped[float] = mapped_column(Float)
    min_y: Mapped[float] = mapped_column(Float)
    max_x: Mapped[float] = mapped_column(Float)
    max_y: Mapped[float] = mapped_column(Float)
    area_px: Mapped[float] = mapped_column(Float)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)

    slide: Mapped[Slide] = relationship(back_populates="rois")
