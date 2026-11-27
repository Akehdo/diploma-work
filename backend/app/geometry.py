"""Small geometry helpers for ROI polygons in level-0 pixels."""

from __future__ import annotations

from collections.abc import Sequence

Point = tuple[float, float]


def polygon_area(ring: Sequence[Point]) -> float:
    """Shoelace area; ring may be closed or open."""
    total = 0.0
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def bbox(ring: Sequence[Point]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    return min(xs), min(ys), max(xs), max(ys)


def inside_image(ring: Sequence[Point], width: int, height: int, tolerance: float = 1.0) -> bool:
    min_x, min_y, max_x, max_y = bbox(ring)
    return (
        min_x >= -tolerance
        and min_y >= -tolerance
        and max_x <= width + tolerance
        and max_y <= height + tolerance
    )
