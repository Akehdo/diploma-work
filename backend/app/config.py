"""Application settings, read from environment variables with the IHC_ prefix."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="IHC_", env_file=".env", extra="ignore")

    # Uploaded slides, thumbnails and the default SQLite database live here.
    storage_dir: Path = REPO_ROOT / "storage"
    # Slides that already exist on the server can be registered from this
    # directory without copying (e.g. the HER2match dataset).
    library_dir: Path = REPO_ROOT / "data"
    # SQLite by default for local development; PostgreSQL in deployment, e.g.
    # postgresql+psycopg://ihc:ihc@localhost:5432/ihc
    database_url: str | None = None

    max_upload_bytes: int = 20 * 1024**3
    slide_cache_size: int = 16
    tile_size: int = 254
    tile_overlap: int = 1
    tile_quality: int = 80
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    # Analysis worker (python -m ml worker). The checkpoint is a best.pt from a
    # training run (runs/<version>/best.pt), copied to models/her2.pt by default.
    # Slide-level HER2 model (python -m ml mil export): used for HER2 when the
    # file is there; otherwise the patch classifier her2_checkpoint is.
    her2_mil_checkpoint: Path | None = REPO_ROOT / "models" / "her2-mil.pt"
    her2_checkpoint: Path = REPO_ROOT / "models" / "her2.pt"
    # Tumour / non-tumour model (python -m ml train on prepare-annotations
    # output). Optional: without it HER2 is scored over all tissue patches.
    tumor_checkpoint: Path | None = REPO_ROOT / "models" / "tumor.pt"
    # Nucleus detector for Ki-67 (python -m ml train-nuclei), runs/<version>/best.pt
    # copied to models/ki67.pt. Optional: without it Ki-67, ER and PR jobs wait in the queue.
    ki67_checkpoint: Path | None = REPO_ROOT / "models" / "ki67.pt"
    # A patch counts as tumour from this P(tumour) on.
    tumor_threshold: float = 0.5
    # 10 % rule: the score is the highest class held by more than this share
    # of the tumour patches.
    her2_min_share: float = 0.10
    # "cuda" fails at start without a GPU, "cpu" never uses one, "auto" picks.
    worker_device: str = "auto"
    worker_batch_size: int = 64
    worker_poll_seconds: float = 2.0

    @property
    def slides_dir(self) -> Path:
        return self.storage_dir / "slides"

    @property
    def thumbnails_dir(self) -> Path:
        return self.storage_dir / "thumbnails"

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{(self.storage_dir / 'app.db').as_posix()}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
