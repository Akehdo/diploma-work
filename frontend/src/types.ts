// Mirrors backend/app/schemas.py.

export type Point = [number, number];

export interface Slide {
  id: string;
  name: string;
  original_filename: string;
  source: "upload" | "library";
  size_bytes: number;
  vendor: string;
  width: number;
  height: number;
  level_count: number;
  mpp_x: number | null;
  mpp_y: number | null;
  objective_power: number | null;
  viewer_offset_x: number;
  viewer_offset_y: number;
  viewer_width: number;
  viewer_height: number;
  created_at: string;
  roi_count: number;
}

export interface LibraryEntry {
  path: string;
  registered: boolean;
}

export type RoiKind = "rectangle" | "polygon";

/** Polygon exterior ring in level-0 pixel coordinates (closed). */
export interface Geometry {
  type: "Polygon";
  coordinates: Point[][];
}

export interface RoiInput {
  name: string;
  kind: RoiKind;
  geometry: Geometry;
}

export interface Roi extends RoiInput {
  id: string;
  slide_id: string;
  version: number;
  bbox: [number, number, number, number];
  area_px: number;
  area_um2: number | null;
  created_at: string;
  updated_at: string;
}
