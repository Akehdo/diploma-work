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
