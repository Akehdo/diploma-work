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

/** What an ROI is for: an area to analyse or a tumour-model annotation. */
export type RoiLabel = "analysis" | "tumor" | "non_tumor";
/** Annotations drawn by a machine start as drafts until someone checks them. */
export type RoiReview = "draft" | "verified";

export interface RoiInput {
  name: string;
  kind: RoiKind;
  geometry: Geometry;
  /** Omitted on update = unchanged. */
  label?: RoiLabel;
  review?: RoiReview;
  author?: string;
}

export interface Roi extends RoiInput {
  label: RoiLabel;
  review: RoiReview;
  author: string;
  id: string;
  slide_id: string;
  version: number;
  bbox: [number, number, number, number];
  area_px: number;
  area_um2: number | null;
  created_at: string;
  updated_at: string;
}

export type AnalysisStatus = "queued" | "running" | "succeeded" | "failed" | "canceled";

/** Which patches the HER2 score was computed on. */
export type ScoreBasis = "tumor" | "all" | "no_tumor";

export interface AnalysisResult {
  model_version: string;
  /** Predicted class name, e.g. "2+". */
  score: string;
  /** Mean class probabilities over the counted patches. */
  probabilities: Record<string, number>;
  /** Tissue patches in the ROI. */
  patch_count: number;
  /**
   * tumor: tumour patches only; all: every tissue patch (no tumour model);
   * no_tumor: every tissue patch because the tumour model found none.
   * null for old results scored by the highest mean probability.
   */
  basis: ScoreBasis | null;
  /** The score is the highest class held by more than this share of the counted patches. */
  min_share: number | null;
  class_shares: Record<string, number> | null;
  counted_patches: number | null;
  tumor_patches: number | null;
  tumor_model_version: string | null;
}

export interface Analysis {
  id: string;
  slide_id: string;
  roi_id: string | null;
  roi_name: string;
  roi_version: number;
  kind: "her2";
  status: AnalysisStatus;
  cancel_requested: boolean;
  patches_total: number | null;
  patches_done: number;
  /** 0..1 once the patch count is known. */
  progress: number | null;
  model_version: string | null;
  error: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  result: AnalysisResult | null;
}

/**
 * Prediction map on a grid in level-0 px: patch (col, row) covers
 * [origin_x + col * step, + footprint) x [origin_y + row * step, + footprint).
 */
export interface Heatmap {
  classes: string[];
  origin_x: number;
  origin_y: number;
  step: number;
  footprint: number;
  cols: number;
  rows: number;
  mpp: number | null;
  viewer_offset_x: number;
  viewer_offset_y: number;
  /** [col, row, p_class0, p_class1, ...] */
  cells: number[][];
  /** P(tumour) per cell, in the order of cells; null without a tumour model. */
  tumor?: number[] | null;
  tumor_threshold?: number | null;
}
