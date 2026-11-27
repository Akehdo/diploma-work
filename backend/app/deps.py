"""Shared FastAPI dependencies."""

from __future__ import annotations

from fastapi import Request

from .config import Settings
from .wsi import SlideCache


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_cache(request: Request) -> SlideCache:
    return request.app.state.slide_cache
