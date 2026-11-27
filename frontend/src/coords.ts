/**
 * Conversions between Annotorious shapes (viewer image coordinates of the
 * Deep Zoom image) and ROI polygons in level-0 coordinates of the WSI.
 *
 * The Deep Zoom image covers only the slide bounds, so
 *   level0 = viewer + viewer_offset.
 * Scale is 1:1: the top Deep Zoom level is level 0.
 */
import type { Geometry, Point, RoiKind } from "./types";

export interface ViewerFrame {
  viewer_offset_x: number;
  viewer_offset_y: number;
  viewer_width: number;
  viewer_height: number;
}

export interface RectShape {
  type: "RECTANGLE";
  geometry: { x: number; y: number; w: number; h: number; rot?: number };
}

export interface PolygonShape {
  type: "POLYGON";
  geometry: { points: number[][] };
}

export type Shape = RectShape | PolygonShape;

export interface Bounds {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

/** Corners of a (possibly rotated) rectangle: TL, TR, BR, BL before rotation. */
export function rectangleCorners(g: RectShape["geometry"]): Point[] {
  const cx = g.x + g.w / 2;
  const cy = g.y + g.h / 2;
  const cos = Math.cos(g.rot ?? 0);
  const sin = Math.sin(g.rot ?? 0);
  const corners: Point[] = [
    [g.x, g.y],
    [g.x + g.w, g.y],
    [g.x + g.w, g.y + g.h],
    [g.x, g.y + g.h],
  ];
  // Annotorious rotates around the centre (SVG rotate, y axis pointing down).
  return corners.map(([x, y]) => {
    const dx = x - cx;
    const dy = y - cy;
    return [cx + dx * cos - dy * sin, cy + dx * sin + dy * cos];
  });
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const round = (v: number) => Math.round(v * 100) / 100;

/**
 * Viewer shape -> ROI geometry in level-0 px. Points are clamped to the image;
 * a rectangle that had to be clipped is no longer a rectangle and is saved as
 * a polygon.
 */
export function shapeToRoi(shape: Shape, frame: ViewerFrame): { kind: RoiKind; geometry: Geometry } {
  const raw: Point[] =
    shape.type === "RECTANGLE"
      ? rectangleCorners(shape.geometry)
      : shape.geometry.points.map((p) => [p?.[0], p?.[1]] as Point);

  let clipped = false;
  const ring = raw.map(([x, y]): Point => {
    const cx = clamp(x, 0, frame.viewer_width);
    const cy = clamp(y, 0, frame.viewer_height);
    if (cx !== x || cy !== y) clipped = true;
    return [round(cx + frame.viewer_offset_x), round(cy + frame.viewer_offset_y)];
  });

  const kind: RoiKind = shape.type === "RECTANGLE" && !clipped ? "rectangle" : "polygon";
  return { kind, geometry: { type: "Polygon", coordinates: [[...ring, ring[0]]] } };
}

/** At least 3 distinct finite points and a non-zero area (closed ring). */
export function isValidRing(ring: Point[]): boolean {
  const open = ring.slice(0, -1);
  if (!open.every((p) => Array.isArray(p) && Number.isFinite(p[0]) && Number.isFinite(p[1]))) return false;
  if (new Set(open.map((p) => `${p[0]},${p[1]}`)).size < 3) return false;
  let area = 0;
  for (let i = 0; i < open.length; i++) {
    const [x1, y1] = open[i];
    const [x2, y2] = open[(i + 1) % open.length];
    area += x1 * y2 - x2 * y1;
  }
  return Math.abs(area) / 2 >= 1;
}

export function boundsOf(points: Point[]): Bounds {
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  return { minX: Math.min(...xs), minY: Math.min(...ys), maxX: Math.max(...xs), maxY: Math.max(...ys) };
}

/** ROI geometry in level-0 px -> Annotorious shape in viewer coordinates. */
export function roiToShape(kind: RoiKind, geometry: Geometry, frame: ViewerFrame): Shape & { geometry: { bounds: Bounds } } {
  const ring = geometry.coordinates[0].slice(0, -1); // drop closing point
  const pts: Point[] = ring.map(([x, y]) => [x - frame.viewer_offset_x, y - frame.viewer_offset_y]);
  const bounds = boundsOf(pts);

  if (kind === "rectangle" && pts.length === 4) {
    const [p0, p1, , p3] = pts;
    const w = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]);
    const h = Math.hypot(p3[0] - p0[0], p3[1] - p0[1]);
    const rot = Math.atan2(p1[1] - p0[1], p1[0] - p0[0]);
    const cx = pts.reduce((s, p) => s + p[0], 0) / 4;
    const cy = pts.reduce((s, p) => s + p[1], 0) / 4;
    return {
      type: "RECTANGLE",
      geometry: { x: cx - w / 2, y: cy - h / 2, w, h, ...(Math.abs(rot) > 1e-9 ? { rot } : {}), bounds },
    };
  }
  return { type: "POLYGON", geometry: { points: pts, bounds } };
}

export function formatArea(areaUm2: number | null, areaPx: number): string {
  if (areaUm2 == null) return `${Math.round(areaPx).toLocaleString("ru-RU")} px²`;
  const mm2 = areaUm2 / 1e6;
  return mm2 >= 0.01 ? `${mm2.toFixed(2)} мм²` : `${Math.round(areaUm2).toLocaleString("ru-RU")} мкм²`;
}
