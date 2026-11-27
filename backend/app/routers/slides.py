"""Slides: upload, library import, metadata, thumbnails and Deep Zoom tiles."""

from __future__ import annotations

import re
import shutil
import uuid
import zipfile
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .. import wsi
from ..config import Settings
from ..db import get_db
from ..deps import get_cache, get_settings_dep
from ..models import Roi, Slide
from ..schemas import LibraryEntry, LibraryImport, SlideOut

router = APIRouter(prefix="/api", tags=["slides"])

UPLOAD_EXTENSIONS = wsi.SINGLE_FILE_EXTENSIONS | {".zip"}
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]+")
_TILE_CACHE_HEADERS = {"Cache-Control": "public, max-age=86400, immutable"}


def _slide_out(slide: Slide, roi_count: int = 0) -> SlideOut:
    out = SlideOut.model_validate(slide)
    out.roi_count = roi_count
    return out


def _get_slide(db: Session, slide_id: str) -> Slide:
    slide = db.get(Slide, slide_id)
    if slide is None:
        raise HTTPException(404, "Slide not found")
    return slide


def _register(
    db: Session,
    settings: Settings,
    cache: wsi.SlideCache,
    *,
    slide_id: str,
    path: Path,
    name: str,
    original_filename: str,
    source: str,
    size_bytes: int,
) -> Slide:
    try:
        opened = cache.get(path)
    except wsi.SlideReadError as exc:
        raise HTTPException(422, str(exc)) from exc
    wsi.write_thumbnail(opened, settings.thumbnails_dir / f"{slide_id}.jpg")
    slide = Slide(
        id=slide_id,
        name=name,
        original_filename=original_filename,
        source=source,
        file_path=str(path),
        size_bytes=size_bytes,
        **opened.info().as_dict(),
    )
    db.add(slide)
    db.commit()
    return slide


def _extract_zip(archive: Path, target: Path) -> None:
    root = target.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            destination = (root / member.filename).resolve()
            if not destination.is_relative_to(root):
                raise HTTPException(422, f"Unsafe path in archive: {member.filename}")
        zf.extractall(root)


def _finish_upload(
    db: Session, settings: Settings, cache: wsi.SlideCache, slide_id: str, upload: Path, name: str
) -> Slide:
    size = upload.stat().st_size
    entry = upload
    if upload.suffix.lower() == ".zip":
        content = upload.parent / "content"
        try:
            _extract_zip(upload, content)
        except zipfile.BadZipFile as exc:
            raise HTTPException(422, "Not a valid zip archive") from exc
        upload.unlink()
        found = wsi.find_slide_file(content)
        if found is None:
            raise HTTPException(422, "No readable slide found in the archive")
        entry = found
    return _register(
        db, settings, cache,
        slide_id=slide_id, path=entry, name=name, original_filename=upload.name,
        source="upload", size_bytes=size,
    )


@router.get("/slides", response_model=list[SlideOut])
def list_slides(db: Session = Depends(get_db)) -> list[SlideOut]:
    counts = dict(db.execute(select(Roi.slide_id, func.count()).group_by(Roi.slide_id)).all())
    slides = db.scalars(select(Slide).order_by(Slide.created_at.desc())).all()
    return [_slide_out(s, counts.get(s.id, 0)) for s in slides]


@router.post("/slides", response_model=SlideOut, status_code=201)
async def upload_slide(
    request: Request,
    filename: str = Query(..., description="Original file name, e.g. case.svs or case.zip"),
    name: str | None = Query(None),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
    cache: wsi.SlideCache = Depends(get_cache),
) -> SlideOut:
    """Upload a slide as the raw request body (application/octet-stream).

    The body is streamed straight to disk, so multi-GB files do not pass
    through memory. Single-file formats (SVS, TIFF, NDPI, ...) are sent as is;
    multi-file formats such as MRXS are sent as a .zip with the .mrxs file and
    its folder.
    """
    safe_name = _SAFE_NAME.sub("_", Path(filename).name).strip() or "slide"
    suffix = Path(safe_name).suffix.lower()
    if suffix not in UPLOAD_EXTENSIONS:
        allowed = ", ".join(sorted(UPLOAD_EXTENSIONS))
        raise HTTPException(415, f"Unsupported file type {suffix or '(none)'}; allowed: {allowed}")

    slide_id = uuid.uuid4().hex
    slide_dir = settings.slides_dir / slide_id
    slide_dir.mkdir(parents=True)
    target = slide_dir / safe_name
    written = 0
    try:
        with target.open("wb") as out:
            async for chunk in request.stream():
                written += len(chunk)
                if written > settings.max_upload_bytes:
                    raise HTTPException(413, "File is larger than the upload limit")
                await run_in_threadpool(out.write, chunk)
        if written == 0:
            raise HTTPException(400, "Empty upload")
        slide = await run_in_threadpool(
            _finish_upload, db, settings, cache, slide_id, target, name or Path(safe_name).stem
        )
    except BaseException:
        shutil.rmtree(slide_dir, ignore_errors=True)
        raise
    return _slide_out(slide)


@router.get("/library", response_model=list[LibraryEntry])
def list_library(
    db: Session = Depends(get_db), settings: Settings = Depends(get_settings_dep)
) -> list[LibraryEntry]:
    """Slide files available on the server for registration without upload."""
    root = settings.library_dir.resolve()
    if not root.is_dir():
        return []
    registered = set(db.scalars(select(Slide.file_path)).all())
    return [
        LibraryEntry(path=path.relative_to(root).as_posix(), registered=str(path) in registered)
        for path in sorted(root.rglob("*"))
        if path.suffix.lower() in wsi.SLIDE_EXTENSIONS and path.is_file()
    ]


@router.post("/slides/import", response_model=SlideOut, status_code=201)
def import_slide(
    body: LibraryImport,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
    cache: wsi.SlideCache = Depends(get_cache),
) -> SlideOut:
    root = settings.library_dir.resolve()
    path = (root / body.path).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise HTTPException(404, "File not found in the library directory")
    if db.scalar(select(Slide).where(Slide.file_path == str(path))):
        raise HTTPException(409, "Slide is already registered")
    slide = _register(
        db, settings, cache,
        slide_id=uuid.uuid4().hex, path=path, name=body.name or path.stem,
        original_filename=path.name, source="library", size_bytes=path.stat().st_size,
    )
    return _slide_out(slide)


@router.get("/slides/{slide_id}", response_model=SlideOut)
def get_slide(slide_id: str, db: Session = Depends(get_db)) -> SlideOut:
    slide = _get_slide(db, slide_id)
    return _slide_out(slide, len(slide.rois))


@router.delete("/slides/{slide_id}", status_code=204)
def delete_slide(
    slide_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
    cache: wsi.SlideCache = Depends(get_cache),
) -> Response:
    slide = _get_slide(db, slide_id)
    cache.evict(Path(slide.file_path))
    source = slide.source
    db.delete(slide)
    db.commit()
    (settings.thumbnails_dir / f"{slide_id}.jpg").unlink(missing_ok=True)
    if source == "upload":  # library files are never deleted by the app
        shutil.rmtree(settings.slides_dir / slide_id, ignore_errors=True)
    return Response(status_code=204)


@router.get("/slides/{slide_id}/thumbnail.jpg")
def get_thumbnail(
    slide_id: str, db: Session = Depends(get_db), settings: Settings = Depends(get_settings_dep)
) -> FileResponse:
    _get_slide(db, slide_id)
    path = settings.thumbnails_dir / f"{slide_id}.jpg"
    if not path.is_file():
        raise HTTPException(404, "Thumbnail not found")
    return FileResponse(path, media_type="image/jpeg")


def _opened(db: Session, cache: wsi.SlideCache, slide_id: str) -> wsi.OpenedSlide:
    slide = _get_slide(db, slide_id)
    try:
        return cache.get(Path(slide.file_path))
    except wsi.SlideReadError as exc:
        raise HTTPException(500, str(exc)) from exc


@router.get("/slides/{slide_id}/image.dzi")
def get_dzi(
    slide_id: str, db: Session = Depends(get_db), cache: wsi.SlideCache = Depends(get_cache)
) -> Response:
    opened = _opened(db, cache, slide_id)
    return Response(opened.dz.get_dzi("jpeg"), media_type="application/xml")


@router.get("/slides/{slide_id}/image_files/{level}/{col}_{row}.jpeg")
def get_tile(
    slide_id: str,
    level: int,
    col: int,
    row: int,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
    cache: wsi.SlideCache = Depends(get_cache),
) -> Response:
    opened = _opened(db, cache, slide_id)
    try:
        data = wsi.render_tile(opened, level, col, row, settings.tile_quality)
    except ValueError as exc:  # invalid level or address
        raise HTTPException(404, "Tile not found") from exc
    return Response(data, media_type="image/jpeg", headers=_TILE_CACHE_HEADERS)
