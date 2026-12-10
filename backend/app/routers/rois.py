"""Regions of interest on a slide, stored in level-0 pixel coordinates."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy import update
from sqlalchemy.orm import Session

from .. import geometry
from ..db import get_db
from ..models import AnalysisJob, Roi, Slide
from ..schemas import Geometry, RoiIn, RoiOut

router = APIRouter(prefix="/api", tags=["rois"])


def _roi_out(roi: Roi, slide: Slide) -> RoiOut:
    area_um2 = None
    if slide.mpp_x and slide.mpp_y:
        area_um2 = roi.area_px * slide.mpp_x * slide.mpp_y
    return RoiOut(
        id=roi.id,
        slide_id=roi.slide_id,
        name=roi.name,
        kind=roi.kind,
        geometry=roi.geometry,
        version=roi.version,
        label=roi.label,
        review=roi.review,
        author=roi.author,
        bbox=(roi.min_x, roi.min_y, roi.max_x, roi.max_y),
        area_px=roi.area_px,
        area_um2=area_um2,
        created_at=roi.created_at,
        updated_at=roi.updated_at,
    )


def _apply(roi: Roi, body: RoiIn, slide: Slide) -> None:
    ring = body.geometry.coordinates[0]
    if not geometry.inside_image(ring, slide.width, slide.height):
        raise HTTPException(422, "ROI lies outside the slide (level-0 coordinates expected)")
    area = geometry.polygon_area(ring)
    if area <= 0:
        raise HTTPException(422, "ROI has zero area")
    roi.name = body.name
    roi.kind = body.kind
    for field in ("label", "review", "author"):
        value = getattr(body, field)
        if value is not None:
            setattr(roi, field, value)
    roi.geometry = body.geometry.model_dump()
    roi.min_x, roi.min_y, roi.max_x, roi.max_y = geometry.bbox(ring)
    roi.area_px = area


def _get_slide(db: Session, slide_id: str) -> Slide:
    slide = db.get(Slide, slide_id)
    if slide is None:
        raise HTTPException(404, "Slide not found")
    return slide


def _get_roi(db: Session, roi_id: str) -> Roi:
    roi = db.get(Roi, roi_id)
    if roi is None:
        raise HTTPException(404, "ROI not found")
    return roi


@router.get("/slides/{slide_id}/rois", response_model=list[RoiOut])
def list_rois(slide_id: str, db: Session = Depends(get_db)) -> list[RoiOut]:
    slide = _get_slide(db, slide_id)
    return [_roi_out(r, slide) for r in slide.rois]


@router.post("/slides/{slide_id}/rois", response_model=RoiOut, status_code=201)
def create_roi(slide_id: str, body: RoiIn, db: Session = Depends(get_db)) -> RoiOut:
    slide = _get_slide(db, slide_id)
    roi = Roi(slide_id=slide_id, label="analysis", review="verified", author="")
    _apply(roi, body, slide)
    db.add(roi)
    db.commit()
    return _roi_out(roi, slide)


@router.put("/rois/{roi_id}", response_model=RoiOut)
def update_roi(roi_id: str, body: RoiIn, db: Session = Depends(get_db)) -> RoiOut:
    roi = _get_roi(db, roi_id)
    # Compare as models: stored JSON has lists, the request has tuples.
    geometry_changed = Geometry.model_validate(roi.geometry) != body.geometry
    _apply(roi, body, roi.slide)
    if geometry_changed:
        # Analysis jobs keep a snapshot of the geometry together with its version.
        roi.version += 1
    db.commit()
    return _roi_out(roi, roi.slide)


@router.delete("/rois/{roi_id}", status_code=204)
def delete_roi(roi_id: str, db: Session = Depends(get_db)) -> Response:
    roi = _get_roi(db, roi_id)
    # Jobs keep their own copy of the geometry; only the link is dropped
    # (SQLite does not enforce ON DELETE SET NULL by itself).
    db.execute(update(AnalysisJob).where(AnalysisJob.roi_id == roi_id).values(roi_id=None))
    db.delete(roi)
    db.commit()
    return Response(status_code=204)
