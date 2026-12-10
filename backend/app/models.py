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
    jobs: Mapped[list[AnalysisJob]] = relationship(
        back_populates="slide", cascade="all, delete-orphan", order_by="AnalysisJob.created_at"
    )


# What an ROI is for: an area to analyse, or a training annotation for the
# tumour / non-tumour model. Annotations start as drafts until reviewed.
ROI_LABELS = ("analysis", "tumor", "non_tumor")
ROI_REVIEWS = ("draft", "verified")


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
    label: Mapped[str] = mapped_column(String(16), default="analysis", server_default="analysis")
    review: Mapped[str] = mapped_column(String(16), default="verified", server_default="verified")
    # Who drew it, e.g. "claude" for machine pre-annotations; empty for the user.
    author: Mapped[str] = mapped_column(String(64), default="", server_default="")

    min_x: Mapped[float] = mapped_column(Float)
    min_y: Mapped[float] = mapped_column(Float)
    max_x: Mapped[float] = mapped_column(Float)
    max_y: Mapped[float] = mapped_column(Float)
    area_px: Mapped[float] = mapped_column(Float)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)

    slide: Mapped[Slide] = relationship(back_populates="rois")


# Analysis job lifecycle: queued -> running -> succeeded | failed | canceled.
JOB_STATUSES = ("queued", "running", "succeeded", "failed", "canceled")
JOB_FINISHED = ("succeeded", "failed", "canceled")


class AnalysisJob(Base):
    """One analysis of one ROI. The ROI geometry is copied at creation time, so
    editing or deleting the ROI later does not change what was analysed."""

    __tablename__ = "analysis_jobs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    slide_id: Mapped[str] = mapped_column(ForeignKey("slides.id", ondelete="CASCADE"), index=True)
    roi_id: Mapped[str | None] = mapped_column(
        ForeignKey("rois.id", ondelete="SET NULL"), nullable=True, index=True
    )
    kind: Mapped[str] = mapped_column(String(16))  # her2 (ki67, er, pr later)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    cancel_requested: Mapped[bool] = mapped_column(default=False)

    roi_name: Mapped[str] = mapped_column(String(255), default="")
    roi_version: Mapped[int] = mapped_column(Integer)
    geometry: Mapped[dict] = mapped_column(JSON)

    patches_total: Mapped[int | None] = mapped_column(Integer, nullable=True)
    patches_done: Mapped[int] = mapped_column(Integer, default=0)
    model_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    error: Mapped[str | None] = mapped_column(String(2000), nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    slide: Mapped[Slide] = relationship(back_populates="jobs")
    result: Mapped[AnalysisResult | None] = relationship(
        back_populates="job", cascade="all, delete-orphan", uselist=False
    )


class AnalysisResult(Base):
    __tablename__ = "analysis_results"

    job_id: Mapped[str] = mapped_column(
        ForeignKey("analysis_jobs.id", ondelete="CASCADE"), primary_key=True
    )
    model_version: Mapped[str] = mapped_column(String(128))
    # Predicted class name ("0", "1+", "2+", "3+") and mean class probabilities
    # over the patches the score was computed on.
    score: Mapped[str] = mapped_column(String(16))
    probabilities: Mapped[dict] = mapped_column(JSON)
    # All tissue patches of the ROI.
    patch_count: Mapped[int] = mapped_column(Integer)
    # Prediction map: grid geometry in level-0 px plus [col, row, p0, p1, ...] per
    # patch, and P(tumour) per patch when a tumour model ran.
    heatmap: Mapped[dict] = mapped_column(JSON)
    # How the score was reached (ml/scoring.py): basis, class shares, tumour
    # patches, model versions. Empty for results from before the 10 % rule,
    # which were the class of the highest mean probability.
    summary: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    job: Mapped[AnalysisJob] = relationship(back_populates="result")
