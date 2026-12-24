from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Must be set before app.main is imported: it builds the default app on import.
_TMP = Path(tempfile.mkdtemp(prefix="ihc-test-"))
os.environ["IHC_STORAGE_DIR"] = str(_TMP / "storage")
os.environ["IHC_LIBRARY_DIR"] = str(_TMP / "library")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import tifffile  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402


def write_tiled_tiff(path: Path, width: int = 1200, height: int = 900) -> Path:
    """Generic tiled TIFF that OpenSlide reads as a one-level slide."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.zeros((height, width, 3), dtype=np.uint8)
    data[..., 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    data[..., 2] = 180
    tifffile.imwrite(path, data, tile=(256, 256), photometric="rgb")
    return path


def write_pyramid_tiff(
    path: Path,
    width: int = 4096,
    height: int = 3072,
    mpp: float | None = 0.25,
    levels: int = 3,
    background: tuple[int, int, int] = (250, 250, 250),
    tissue: list[tuple[int, int, int, int]] | None = None,
    tissue_color: tuple[int, int, int] = (150, 95, 60),
    gradient: bool = False,
) -> Path:
    """Pyramidal TIFF (downsamples 1, 2, 4, ...) that OpenSlide reads with mpp.

    `tissue` is a list of (x, y, w, h) boxes in level-0 pixels painted with a
    saturated, DAB-like colour on a pale background. With `gradient=True` the
    red channel encodes x (red = x * 255 // width) so tests can check which
    area a patch came from.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    base = np.empty((height, width, 3), dtype=np.uint8)
    base[...] = background
    for x, y, w, h in tissue or []:
        base[y : y + h, x : x + w] = tissue_color
    if gradient:
        base[..., 0] = (np.arange(width) * 255 // width).astype(np.uint8)[None, :]
    with tifffile.TiffWriter(path) as tw:
        for level in range(levels):
            factor = 2**level
            image = np.ascontiguousarray(base[::factor, ::factor])
            extra = {}
            if mpp is not None:
                px_per_cm = 1e4 / (mpp * factor)
                extra = {"resolution": (px_per_cm, px_per_cm), "resolutionunit": "CENTIMETER"}
            tw.write(
                image,
                tile=(256, 256),
                photometric="rgb",
                compression="zlib",
                subfiletype=0 if level == 0 else 1,
                **extra,
            )
    return path


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        storage_dir=tmp_path / "storage",
        library_dir=tmp_path / "library",
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
    )


@pytest.fixture
def client(settings: Settings) -> TestClient:
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture
def tiff_file(tmp_path: Path) -> Path:
    return write_tiled_tiff(tmp_path / "src" / "sample.tif")
