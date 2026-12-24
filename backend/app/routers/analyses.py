"""Analysis jobs: queue an ROI for analysis, follow progress, cancel, read results.

Jobs are rows in the database; the analysis worker (`python -m ml worker`)
picks queued jobs, runs the model and writes the result back. The API itself
never loads a model.
"""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Response
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import JOB_FINISHED, AnalysisJob, Roi, Slide
from ..schemas import AnalysisIn, AnalysisOut, AnalysisResultOut, HeatmapOut

router = APIRouter(prefix="/api", tags=["analyses"])

# RGBA per HER2 class for the PNG overlay: 0, 1+, 2+, 3+.
CLASS_COLORS = {
    "0": (66, 133, 244),
    "1+": (251, 192, 45),
    "2+": (245, 124, 0),
    "3+": (211, 47, 47),
    # Ki-67 nuclei, same as frontend/src/heatmap.ts.
    "negative": (67, 160, 71),
    "positive": (229, 57, 53),
    # ER / PR intensity of positive nuclei.
    "weak": (253, 216, 53),
    "moderate": (245, 124, 0),
    "strong": (183, 28, 28),
}
OVERLAY_ALPHA = 150
# Patches the tumour model called non-tumour, which the score ignores.
IGNORED_ALPHA = 40


def _out(job: AnalysisJob) -> AnalysisOut:
    progress = None
    if job.patches_total:
        progress = min(job.patches_done / job.patches_total, 1.0)
    elif job.status == "succeeded":
        progress = 1.0
    result = None
    if job.result is not None:
        result = AnalysisResultOut(
            model_version=job.result.model_version,
            score=job.result.score,
            probabilities=job.result.probabilities,
            patch_count=job.result.patch_count,
            **{k: v for k, v in (job.result.summary or {}).items() if k in AnalysisResultOut.model_fields},
        )
    return AnalysisOut(
        id=job.id,
        slide_id=job.slide_id,
        roi_id=job.roi_id,
        roi_name=job.roi_name,
        roi_version=job.roi_version,
        kind=job.kind,
        status=job.status,
        cancel_requested=job.cancel_requested,
        patches_total=job.patches_total,
        patches_done=job.patches_done,
        progress=progress,
        model_version=job.model_version,
        error=job.error,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
        result=result,
    )


def _get_job(db: Session, job_id: str) -> AnalysisJob:
    job = db.get(AnalysisJob, job_id)
    if job is None:
        raise HTTPException(404, "Analysis not found")
    return job


@router.post("/rois/{roi_id}/analyses", response_model=AnalysisOut, status_code=202)
def create_analysis(roi_id: str, body: AnalysisIn, db: Session = Depends(get_db)) -> AnalysisOut:
    roi = db.get(Roi, roi_id)
    if roi is None:
        raise HTTPException(404, "ROI not found")
    job = AnalysisJob(
        slide_id=roi.slide_id,
        roi_id=roi.id,
        kind=body.kind,
        roi_name=roi.name,
        roi_version=roi.version,
        geometry=roi.geometry,
    )
    db.add(job)
    db.commit()
    return _out(job)


@router.get("/analyses", response_model=list[AnalysisOut])
def list_analyses(
    slide_id: str | None = None,
    roi_id: str | None = None,
    status: str | None = None,
    limit: int = Query(100, ge=1, le=1000),
    db: Session = Depends(get_db),
) -> list[AnalysisOut]:
    query = select(AnalysisJob).order_by(AnalysisJob.created_at.desc()).limit(limit)
    if slide_id:
        query = query.where(AnalysisJob.slide_id == slide_id)
    if roi_id:
        query = query.where(AnalysisJob.roi_id == roi_id)
    if status:
        query = query.where(AnalysisJob.status == status)
    return [_out(job) for job in db.scalars(query)]


@router.get("/analyses/{job_id}", response_model=AnalysisOut)
def get_analysis(job_id: str, db: Session = Depends(get_db)) -> AnalysisOut:
    return _out(_get_job(db, job_id))


@router.post("/analyses/{job_id}/cancel", response_model=AnalysisOut)
def cancel_analysis(job_id: str, db: Session = Depends(get_db)) -> AnalysisOut:
    """Queued jobs are canceled at once; running ones stop after the current batch."""
    job = _get_job(db, job_id)
    if job.status in JOB_FINISHED:
        raise HTTPException(409, f"Analysis already {job.status}")
    job.cancel_requested = True
    if job.status == "queued":
        job.status = "canceled"
        job.finished_at = datetime.now(timezone.utc)
    db.commit()
    return _out(job)


@router.delete("/analyses/{job_id}", status_code=204)
def delete_analysis(job_id: str, db: Session = Depends(get_db)) -> Response:
    job = _get_job(db, job_id)
    if job.status == "running":
        raise HTTPException(409, "Cancel the running analysis first")
    db.delete(job)
    db.commit()
    return Response(status_code=204)


def _heatmap(db: Session, job_id: str) -> tuple[AnalysisJob, dict]:
    job = _get_job(db, job_id)
    if job.result is None:
        raise HTTPException(409 if job.status not in JOB_FINISHED else 404, "No prediction map for this analysis")
    return job, job.result.heatmap


@router.get("/analyses/{job_id}/heatmap", response_model=HeatmapOut)
def get_heatmap(job_id: str, db: Session = Depends(get_db)) -> HeatmapOut:
    job, heatmap = _heatmap(db, job_id)
    slide: Slide = job.slide
    return HeatmapOut(
        **heatmap,
        viewer_offset_x=slide.viewer_offset_x,
        viewer_offset_y=slide.viewer_offset_y,
    )


@router.get("/analyses/{job_id}/heatmap.png")
def get_heatmap_png(job_id: str, db: Session = Depends(get_db)) -> Response:
    """One pixel per grid cell, coloured by the predicted class; faint where the
    tumour model saw no tumour.

    Stretch it over the grid: level-0 box from (origin_x, origin_y) with size
    (cols * step, rows * step); see the JSON variant for those numbers.
    """
    _, heatmap = _heatmap(db, job_id)
    image = np.zeros((heatmap["rows"], heatmap["cols"], 4), dtype=np.uint8)
    classes = heatmap["classes"]
    tumor = heatmap.get("tumor")
    threshold = heatmap.get("tumor_threshold") or 0.5
    for i, cell in enumerate(heatmap["cells"]):
        col, row, probs = int(cell[0]), int(cell[1]), cell[2:]
        name = classes[int(np.argmax(probs))]
        image[row, col, :3] = CLASS_COLORS.get(name, (128, 128, 128))
        image[row, col, 3] = IGNORED_ALPHA if tumor is not None and tumor[i] < threshold else OVERLAY_ALPHA
    buffer = BytesIO()
    Image.fromarray(image, "RGBA").save(buffer, "PNG")
    return Response(buffer.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})
