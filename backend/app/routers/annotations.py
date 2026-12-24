"""Training annotations (tumour / non-tumour ROIs) as a portable JSON file.

Slides are referenced by their path relative to the slide library, so the
file can be committed and used on another machine where the same slides
live under a different root (`python -m ml prepare-annotations`).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import Settings
from ..db import get_db
from ..deps import get_settings_dep
from ..models import Roi, Slide

router = APIRouter(prefix="/api", tags=["annotations"])

ANNOTATION_LABELS = ("tumor", "non_tumor")
FORMAT = 1


def library_path(slide: Slide, library_dir: Path) -> str | None:
    """Slide path relative to the library, or None for uploaded slides."""
    if slide.source != "library":
        return None
    try:
        return Path(slide.file_path).resolve().relative_to(library_dir.resolve()).as_posix()
    except ValueError:
        return None


@router.get("/annotations")
def export_annotations(
    include_drafts: bool = Query(True, description="also export unreviewed (draft) regions"),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> dict:
    query = select(Roi).where(Roi.label.in_(ANNOTATION_LABELS))
    if not include_drafts:
        query = query.where(Roi.review == "verified")
    by_slide: dict[str, list[Roi]] = {}
    for roi in db.scalars(query.order_by(Roi.created_at)):
        by_slide.setdefault(roi.slide_id, []).append(roi)

    slides, skipped = [], []
    for slide in db.scalars(select(Slide).where(Slide.id.in_(by_slide)).order_by(Slide.name)):
        path = library_path(slide, settings.library_dir)
        if path is None:
            skipped.append({"name": slide.name, "reason": "uploaded slide, not in the library"})
            continue
        slides.append(
            {
                "path": path,
                "name": slide.name,
                "width": slide.width,
                "height": slide.height,
                "mpp": slide.mpp_x,
                "rois": [
                    {
                        "id": roi.id,
                        "label": roi.label,
                        "review": roi.review,
                        "author": roi.author,
                        "geometry": roi.geometry,
                    }
                    for roi in by_slide[slide.id]
                ],
            }
        )
    return {
        "format": FORMAT,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "labels": list(ANNOTATION_LABELS),
        "include_drafts": include_drafts,
        "slides": slides,
        "skipped": skipped,
    }
