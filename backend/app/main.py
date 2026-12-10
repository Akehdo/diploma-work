"""FastAPI application entry point.

Run from the backend directory:
    uvicorn app.main:app --reload
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import Settings, get_settings
from .db import init_engine
from .routers import analyses, annotations, rois, slides
from .wsi import SlideCache


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    settings.slides_dir.mkdir(parents=True, exist_ok=True)
    settings.thumbnails_dir.mkdir(parents=True, exist_ok=True)
    init_engine(settings.resolved_database_url)

    # Docs live under /api so they are reachable through the same proxy as the API.
    app = FastAPI(
        title="IHC WSI Analysis API",
        version="0.1.0",
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.settings = settings
    app.state.slide_cache = SlideCache(
        settings.slide_cache_size, settings.tile_size, settings.tile_overlap
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(slides.router)
    app.include_router(rois.router)
    app.include_router(analyses.router)
    app.include_router(annotations.router)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
