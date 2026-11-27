"""WSI access through OpenSlide: inspection, thumbnails and Deep Zoom tiles."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path

import openslide
from openslide import OpenSlide, OpenSlideError
from openslide.deepzoom import DeepZoomGenerator

# Extensions OpenSlide can open as a single entry file. MRXS / VMS / VMU need
# companion files next to them, so they are accepted only inside a .zip upload
# or registered from the library directory.
SINGLE_FILE_EXTENSIONS = {".svs", ".tif", ".tiff", ".ndpi", ".scn", ".svslide", ".bif", ".dcm"}
MULTI_FILE_EXTENSIONS = {".mrxs", ".vms", ".vmu"}
SLIDE_EXTENSIONS = SINGLE_FILE_EXTENSIONS | MULTI_FILE_EXTENSIONS


class SlideReadError(Exception):
    pass


@dataclass(frozen=True)
class SlideInfo:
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

    def as_dict(self) -> dict:
        return asdict(self)


def _float(value: str | None) -> float | None:
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


class OpenedSlide:
    def __init__(self, path: Path, tile_size: int, overlap: int) -> None:
        self.slide = OpenSlide(str(path))
        self.dz = DeepZoomGenerator(self.slide, tile_size, overlap, limit_bounds=True)
        props = self.slide.properties
        # Same offset DeepZoomGenerator applies internally with limit_bounds=True.
        self.offset = (
            int(props.get(openslide.PROPERTY_NAME_BOUNDS_X, 0)),
            int(props.get(openslide.PROPERTY_NAME_BOUNDS_Y, 0)),
        )

    def info(self) -> SlideInfo:
        props = self.slide.properties
        width, height = self.slide.dimensions
        viewer_width, viewer_height = self.dz.level_dimensions[-1]
        return SlideInfo(
            vendor=props.get(openslide.PROPERTY_NAME_VENDOR, "unknown"),
            width=width,
            height=height,
            level_count=self.slide.level_count,
            mpp_x=_float(props.get(openslide.PROPERTY_NAME_MPP_X)),
            mpp_y=_float(props.get(openslide.PROPERTY_NAME_MPP_Y)),
            objective_power=_float(props.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER)),
            viewer_offset_x=self.offset[0],
            viewer_offset_y=self.offset[1],
            viewer_width=viewer_width,
            viewer_height=viewer_height,
        )


class SlideCache:
    """Keeps recently used slides open; opening an MRXS file is expensive."""

    def __init__(self, capacity: int, tile_size: int, overlap: int) -> None:
        self.capacity = capacity
        self.tile_size = tile_size
        self.overlap = overlap
        self._lock = threading.Lock()
        self._items: OrderedDict[str, OpenedSlide] = OrderedDict()

    def get(self, path: Path) -> OpenedSlide:
        key = str(path)
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        opened = open_slide(path, self.tile_size, self.overlap)
        with self._lock:
            # Another request may have opened it meanwhile; keep the first one.
            if key in self._items:
                return self._items[key]
            self._items[key] = opened
            while len(self._items) > self.capacity:
                # Not closed explicitly: a tile request may still be using it.
                self._items.popitem(last=False)
        return opened

    def evict(self, path: Path) -> None:
        with self._lock:
            self._items.pop(str(path), None)


def open_slide(path: Path, tile_size: int, overlap: int) -> OpenedSlide:
    if OpenSlide.detect_format(str(path)) is None:
        raise SlideReadError(f"Unsupported or unreadable slide format: {path.name}")
    try:
        return OpenedSlide(path, tile_size, overlap)
    except OpenSlideError as exc:
        raise SlideReadError(f"OpenSlide could not open {path.name}: {exc}") from exc


def find_slide_file(directory: Path) -> Path | None:
    """Pick the slide entry file inside an extracted archive."""
    candidates = sorted(
        (p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in SLIDE_EXTENSIONS),
        key=lambda p: (p.suffix.lower() not in MULTI_FILE_EXTENSIONS, len(p.parts), p.name),
    )
    for candidate in candidates:
        if OpenSlide.detect_format(str(candidate)) is not None:
            return candidate
    return None


def write_thumbnail(opened: OpenedSlide, target: Path, max_size: int = 512) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    image = opened.slide.get_thumbnail((max_size, max_size)).convert("RGB")
    image.save(target, "JPEG", quality=85)


def render_tile(opened: OpenedSlide, level: int, col: int, row: int, quality: int) -> bytes:
    tile = opened.dz.get_tile(level, (col, row))
    buffer = BytesIO()
    tile.convert("RGB").save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()
