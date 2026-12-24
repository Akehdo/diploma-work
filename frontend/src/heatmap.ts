/**
 * Prediction map rendering: per-patch class probabilities -> RGBA pixels that
 * are drawn as an image over the slide in OpenSeadragon.
 */
import type { AnalysisKind, Heatmap } from "./types";

export type HeatmapMode = "class" | "score" | "tumor" | "attention" | "nuclei";
type Rgb = [number, number, number];

/** Same colours as the PNG endpoint of the backend (app/routers/analyses.py). */
export const CLASS_COLORS: Record<string, Rgb> = {
  "0": [66, 133, 244],
  "1+": [251, 192, 45],
  "2+": [245, 124, 0],
  "3+": [211, 47, 47],
  // Ki-67 nuclei: contrasting with the blue haematoxylin and the brown DAB they sit on.
  negative: [67, 160, 71],
  positive: [229, 57, 53],
  // ER / PR intensity of positive nuclei: yellow -> orange -> dark red, like 1+ -> 3+.
  weak: [253, 216, 53],
  moderate: [245, 124, 0],
  strong: [183, 28, 28],
};

/** Ki-67 class names as the panel shows them. */
export const NUCLEUS_LABELS: Record<string, string> = { negative: "Ki-67−", positive: "Ki-67+" };
/** ER / PR intensity grades: short for the bars, long for the legend. */
const INTENSITY_SHORT: Record<string, string> = { weak: "слаб.", moderate: "умер.", strong: "сильн." };
const INTENSITY_LONG: Record<string, string> = { weak: "слабые", moderate: "умеренные", strong: "сильные" };

/** Nuclear marker analyses: their maps are nuclei, not patch classes. */
export const isNuclearKind = (kind?: AnalysisKind) => kind === "ki67" || kind === "er" || kind === "pr";

/** How a class is named in the panel for an analysis of this kind. */
export function classLabel(name: string, kind?: AnalysisKind, long = false): string {
  if (kind === "er" || kind === "pr") {
    if (name === "negative") return `${kind.toUpperCase()}−`;
    return (long ? INTENSITY_LONG : INTENSITY_SHORT)[name] ?? name;
  }
  if (kind === "ki67") return NUCLEUS_LABELS[name] ?? name;
  return name;
}
const FALLBACK: Rgb = [128, 128, 128];
/** Same pink as tumour ROIs (roiLabels.ts). */
export const TUMOR_COLOR: Rgb = [216, 27, 96];
/** Patches the tumour model called non-tumour: the HER2 score ignores them. */
export const IGNORED_ALPHA = 40;

/** Tumour map: one hue, opacity from P(tumour). */
export function tumorColor(p: number): [number, number, number, number] {
  return [...TUMOR_COLOR, Math.round(25 + 195 * Math.min(Math.max(p, 0), 1))];
}

export const ATTENTION_COLOR: Rgb = [123, 31, 162];

/** Attention map: one hue, opacity from the weight of the patch in the score. */
export function attentionColor(a: number): [number, number, number, number] {
  return [...ATTENTION_COLOR, Math.round(10 + 215 * Math.sqrt(Math.min(Math.max(a, 0), 1)))];
}

export function argmax(values: number[]): number {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}

/** Expected class index, sum(i * p_i): 0 for all-"0", n-1 for all-"3+". */
export function expectedScore(probs: number[]): number {
  return probs.reduce((sum, p, i) => sum + i * p, 0);
}

/** Colour on the 0 -> 1+ -> 2+ -> 3+ ramp for t in [0, 1]. */
export function rampColor(t: number, classes: string[]): Rgb {
  const stops = classes.map((c) => CLASS_COLORS[c] ?? FALLBACK);
  if (stops.length === 1) return stops[0];
  const x = Math.min(Math.max(t, 0), 1) * (stops.length - 1);
  const i = Math.min(Math.floor(x), stops.length - 2);
  const f = x - i;
  return stops[i].map((v, k) => Math.round(v + (stops[i + 1][k] - v) * f)) as Rgb;
}

/**
 * "class": colour of the most likely class, more opaque when the model is
 * more confident. "score": colour of the expected score on the class ramp.
 */
export function cellColor(probs: number[], classes: string[], mode: HeatmapMode): [number, number, number, number] {
  const n = classes.length;
  if (mode === "score") {
    return [...rampColor(expectedScore(probs) / Math.max(n - 1, 1), classes), 170];
  }
  const best = argmax(probs);
  const chance = 1 / n;
  const confidence = n > 1 ? (probs[best] - chance) / (1 - chance) : 1;
  const alpha = Math.round(90 + 130 * Math.min(Math.max(confidence, 0), 1));
  return [...(CLASS_COLORS[classes[best]] ?? FALLBACK), alpha];
}

/** Pixels per grid cell: crisp cells when zoomed in, canvas side <= maxSide. */
export function heatmapScale(cols: number, rows: number, maxSide = 4096, maxScale = 16): number {
  return Math.max(1, Math.min(maxScale, Math.floor(maxSide / Math.max(cols, rows, 1))));
}

export interface HeatmapPixels {
  width: number;
  height: number;
  data: Uint8ClampedArray;
}

/**
 * RGBA buffer, `scale` pixels per cell; cells without a patch stay transparent.
 * With tumour probabilities, the HER2 modes fade the non-tumour cells the
 * score ignores; the "tumor" mode needs them and is empty without, as the
 * "attention" mode is without attention weights.
 */
export function renderHeatmapPixels(h: Heatmap, mode: HeatmapMode, scale = 1): HeatmapPixels {
  const width = h.cols * scale;
  const height = h.rows * scale;
  const data = new Uint8ClampedArray(width * height * 4);
  const tumor = h.tumor ?? null;
  const threshold = h.tumor_threshold ?? 0.5;
  for (let i = 0; i < h.cells.length; i++) {
    const cell = h.cells[i];
    const col = cell[0];
    const row = cell[1];
    if (col < 0 || row < 0 || col >= h.cols || row >= h.rows) continue;
    let rgba: [number, number, number, number];
    if (mode === "tumor") {
      if (!tumor) continue;
      rgba = tumorColor(tumor[i]);
    } else if (mode === "attention") {
      if (!h.attention) continue;
      rgba = attentionColor(h.attention[i]);
    } else {
      rgba = cellColor(cell.slice(2), h.classes, mode);
      if (tumor && tumor[i] < threshold) rgba[3] = Math.min(rgba[3], IGNORED_ALPHA);
    }
    for (let dy = 0; dy < scale; dy++) {
      let offset = ((row * scale + dy) * width + col * scale) * 4;
      for (let dx = 0; dx < scale; dx++, offset += 4) data.set(rgba, offset);
    }
  }
  return { width, height, data };
}

/**
 * Where the map goes in OpenSeadragon viewport coordinates (image width = 1).
 * Viewer pixels are level-0 pixels minus the slide's viewer offset.
 */
export function heatmapPlacement(
  h: Heatmap,
  viewerWidth: number,
): { x: number; y: number; width: number; height: number } {
  return {
    x: (h.origin_x - h.viewer_offset_x) / viewerWidth,
    y: (h.origin_y - h.viewer_offset_y) / viewerWidth,
    width: (h.cols * h.step) / viewerWidth,
    height: (h.rows * h.step) / viewerWidth,
  };
}

/** Pixels per level-0 pixel of the nuclei canvas: its longest side <= maxSide. */
export function nucleiScale(h: Heatmap, maxSide = 4096): number {
  return Math.min(1, maxSide / Math.max(h.cols * h.step, h.rows * h.step, 1));
}

/**
 * Nuclei as rings on a transparent canvas over the grid box (browser only):
 * radius ~3 um, never thinner than what can be seen.
 */
export function nucleiDataUrl(h: Heatmap): string {
  const scale = nucleiScale(h);
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(h.cols * h.step * scale));
  canvas.height = Math.max(1, Math.round(h.rows * h.step * scale));
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas 2D is not available");
  const mpp0 = h.mpp && h.footprint ? (h.mpp * 256) / h.footprint : 0.25; // um per level-0 px (256 px patches)
  const radius = Math.max(2, (3 / mpp0) * scale);
  ctx.lineWidth = Math.max(1, radius / 3);
  const byClass = new Map<number, number[][]>();
  for (const p of h.points ?? []) byClass.set(p[2], [...(byClass.get(p[2]) ?? []), p]);
  for (const [cls, pts] of byClass) {
    ctx.strokeStyle = `rgb(${(CLASS_COLORS[h.classes[cls]] ?? FALLBACK).join(",")})`;
    ctx.beginPath();
    for (const [x, y] of pts) {
      const cx = (x - h.origin_x) * scale;
      const cy = (y - h.origin_y) * scale;
      ctx.moveTo(cx + radius, cy);
      ctx.arc(cx, cy, radius, 0, 2 * Math.PI);
    }
    ctx.stroke();
  }
  return canvas.toDataURL("image/png");
}

/** Canvas data URL of the map (browser only). */
export function heatmapDataUrl(h: Heatmap, mode: HeatmapMode): string {
  if (mode === "nuclei") return nucleiDataUrl(h);
  const scale = heatmapScale(h.cols, h.rows);
  const pixels = renderHeatmapPixels(h, mode, scale);
  const canvas = document.createElement("canvas");
  canvas.width = pixels.width;
  canvas.height = pixels.height;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas 2D is not available");
  const image = ctx.createImageData(pixels.width, pixels.height);
  image.data.set(pixels.data);
  ctx.putImageData(image, 0, 0);
  return canvas.toDataURL("image/png");
}
