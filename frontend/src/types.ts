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

/**
 * her2: membrane score from patch classes; ki67: nuclei counted one by one;
 * er / pr: the same nuclei graded by DAB intensity, scored by Allred.
 */
export type AnalysisKind = "her2" | "ki67" | "er" | "pr";

/** ER / PR: Allred score (Allred et al., 1998). */
export interface AllredScore {
  /** PS 0-5 from the share of positive nuclei. */
  proportion_score: number;
  /** IS 0-3 from the median DAB density of the positive nuclei. */
  intensity_score: number;
  /** PS + IS, 0-8. */
  total: number;
  /** positive when total >= 3. */
  status: "positive" | "negative";
  median_dab?: number | null;
  dab_thresholds?: number[] | null;
}

export type AnalysisStatus = "queued" | "running" | "succeeded" | "failed" | "canceled";

/** Which patches the HER2 score was computed on. */
export type ScoreBasis = "tumor" | "all" | "no_tumor" | "attention";

export interface AnalysisResult {
  model_version: string;
  /** HER2 class, e.g. "2+", the Ki-67 index, e.g. "23.4%", or the ER / PR Allred score, e.g. "7/8 (+)". */
  score: string;
  /** HER2: mean class probabilities over the counted patches; Ki-67, ER, PR: share of nuclei per class. */
  probabilities: Record<string, number>;
  /** Tissue patches in the ROI. */
  patch_count: number;
  /**
   * tumor: tumour patches only; all: every tissue patch (no tumour model);
   * no_tumor: every tissue patch because the tumour model found none;
   * attention: ink-free patches weighted by the slide-level model.
   * null for old results scored by the highest mean probability.
   */
  basis: ScoreBasis | null;
  /** The score is the highest class held by more than this share of the counted patches. */
  min_share: number | null;
  class_shares: Record<string, number> | null;
  counted_patches: number | null;
  /** Patches left out because of surgical ink. */
  ink_patches?: number | null;
  tumor_patches: number | null;
  tumor_model_version: string | null;
  /** Ki-67: nuclei per class ("negative", "positive"); ER / PR: per intensity ("negative" .. "strong"). */
  nuclei?: Record<string, number> | null;
  /** Ki-67, ER, PR: positive / all counted nuclei. */
  index?: number | null;
  allred?: AllredScore | null;
}

export interface Analysis {
  id: string;
  slide_id: string;
  roi_id: string | null;
  roi_name: string;
  roi_version: number;
  kind: AnalysisKind;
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
  /** Slide-level HER2 model: weight of each cell in the score, 1 for the heaviest. */
  attention?: number[] | null;
  /** "nuclei" for Ki-67, ER, PR: cells hold the share of nuclei per class. */
  kind?: "patches" | "nuclei";
  /** Ki-67, ER, PR: [x, y, class index] per detected nucleus, level-0 px. */
  points?: number[][] | null;
}
