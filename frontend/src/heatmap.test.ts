import { describe, expect, it } from "vitest";
import {
  ATTENTION_COLOR,
  CLASS_COLORS,
  argmax,
  classLabel,
  isNuclearKind,
  cellColor,
  expectedScore,
  heatmapPlacement,
  heatmapScale,
  IGNORED_ALPHA,
  nucleiScale,
  rampColor,
  renderHeatmapPixels,
  TUMOR_COLOR,
  tumorColor,
} from "./heatmap";
import type { Heatmap } from "./types";

const CLASSES = ["0", "1+", "2+", "3+"];

const map: Heatmap = {
  classes: CLASSES,
  origin_x: 17000,
  origin_y: 42000,
  step: 512,
  footprint: 512,
  cols: 3,
  rows: 2,
  mpp: 0.5,
  viewer_offset_x: 16384,
  viewer_offset_y: 41472,
  cells: [
    [0, 0, 0.9, 0.05, 0.03, 0.02],
    [2, 1, 0.0, 0.0, 0.1, 0.9],
  ],
};

describe("scores", () => {
  it("argmax and expected score", () => {
    expect(argmax([0.1, 0.6, 0.3])).toBe(1);
    expect(expectedScore([1, 0, 0, 0])).toBe(0);
    expect(expectedScore([0, 0, 0, 1])).toBe(3);
    expect(expectedScore([0.5, 0, 0, 0.5])).toBe(1.5);
  });

  it("ramp passes through the class colours", () => {
    expect(rampColor(0, CLASSES)).toEqual(CLASS_COLORS["0"]);
    expect(rampColor(1 / 3, CLASSES)).toEqual(CLASS_COLORS["1+"]);
    expect(rampColor(1, CLASSES)).toEqual(CLASS_COLORS["3+"]);
    expect(rampColor(2, CLASSES)).toEqual(CLASS_COLORS["3+"]);
  });

  it("class mode: colour of the winner, opacity grows with confidence", () => {
    const sure = cellColor([0, 0, 0, 1], CLASSES, "class");
    const unsure = cellColor([0.2, 0.2, 0.2, 0.4], CLASSES, "class");
    expect(sure.slice(0, 3)).toEqual(CLASS_COLORS["3+"]);
    expect(unsure.slice(0, 3)).toEqual(CLASS_COLORS["3+"]);
    expect(sure[3]).toBe(220);
    expect(unsure[3]).toBeLessThan(sure[3]);
    expect(cellColor([0.25, 0.25, 0.25, 0.25], CLASSES, "class")[3]).toBe(90);
  });

  it("score mode uses the expected score", () => {
    expect(cellColor([0, 0, 1, 0], CLASSES, "score")).toEqual([...CLASS_COLORS["2+"], 170]);
  });
});

describe("rendering", () => {
  it("scale keeps the canvas within limits", () => {
    expect(heatmapScale(100, 50)).toBe(16);
    expect(heatmapScale(1000, 300)).toBe(4);
    expect(heatmapScale(9000, 10)).toBe(1);
  });

  it("paints only cells with a patch", () => {
    const px = renderHeatmapPixels(map, "class", 2);
    expect([px.width, px.height]).toEqual([6, 4]);
    const at = (x: number, y: number) => Array.from(px.data.slice((y * px.width + x) * 4, (y * px.width + x) * 4 + 4));
    // Cell (0, 0) covers pixels (0..1, 0..1).
    expect(at(0, 0).slice(0, 3)).toEqual(CLASS_COLORS["0"]);
    expect(at(1, 1).slice(0, 3)).toEqual(CLASS_COLORS["0"]);
    // Cell (2, 1) covers pixels (4..5, 2..3).
    expect(at(5, 3).slice(0, 3)).toEqual(CLASS_COLORS["3+"]);
    // Cell (1, 0) has no patch.
    expect(at(2, 0)).toEqual([0, 0, 0, 0]);
  });

  it("places the map in viewer coordinates", () => {
    const p = heatmapPlacement(map, 97536);
    expect(p.x).toBeCloseTo((17000 - 16384) / 97536);
    expect(p.y).toBeCloseTo((42000 - 41472) / 97536);
    expect(p.width).toBeCloseTo((3 * 512) / 97536);
    expect(p.height).toBeCloseTo((2 * 512) / 97536);
  });
});

describe("tumour probabilities", () => {
  const withTumor: Heatmap = { ...map, tumor: [0.1, 0.9], tumor_threshold: 0.5 };
  const alphaAt = (px: { width: number; data: Uint8ClampedArray }, col: number, row: number) =>
    px.data[(row * px.width + col) * 4 + 3];

  it("HER2 modes fade the cells the score ignores", () => {
    const px = renderHeatmapPixels(withTumor, "class");
    expect(alphaAt(px, 0, 0)).toBe(IGNORED_ALPHA);
    expect(alphaAt(px, 2, 1)).toBeGreaterThan(IGNORED_ALPHA);
    // Without a tumour model nothing is faded.
    expect(alphaAt(renderHeatmapPixels(map, "class"), 0, 0)).toBeGreaterThan(IGNORED_ALPHA);
  });

  it("tumour mode: one hue, more opaque where tumour is likely", () => {
    const px = renderHeatmapPixels(withTumor, "tumor");
    expect(Array.from(px.data.slice(0, 3))).toEqual(TUMOR_COLOR);
    expect(alphaAt(px, 2, 1)).toBeGreaterThan(alphaAt(px, 0, 0));
    expect(tumorColor(1)[3]).toBe(220);
    expect(tumorColor(-1)[3]).toBe(25);
  });

  it("tumour mode is empty without a tumour model", () => {
    expect(renderHeatmapPixels(map, "tumor").data.every((v) => v === 0)).toBe(true);
  });
});

describe("Ki-67 nuclei", () => {
  const nuclei: Heatmap = {
    ...map,
    kind: "nuclei",
    classes: ["negative", "positive"],
    cells: [[0, 0, 0.25, 0.75]],
    points: [[17100, 42100, 1]],
  };
  it("canvas fits 4096 px and keeps level-0 pixels when the ROI is small", () => {
    expect(nucleiScale(nuclei)).toBe(1);
    expect(nucleiScale({ ...nuclei, cols: 100, rows: 10 })).toBeCloseTo(4096 / (100 * 512));
  });
  it("index map runs from the negative to the positive colour", () => {
    expect(cellColor([1, 0], nuclei.classes, "score").slice(0, 3)).toEqual(CLASS_COLORS.negative);
    expect(cellColor([0, 1], nuclei.classes, "score").slice(0, 3)).toEqual(CLASS_COLORS.positive);
  });
});

describe("ER / PR intensity", () => {
  const classes = ["negative", "weak", "moderate", "strong"];
  it("H-score map runs from negative through weak and moderate to strong", () => {
    expect(cellColor([1, 0, 0, 0], classes, "score").slice(0, 3)).toEqual(CLASS_COLORS.negative);
    expect(cellColor([0, 0, 1, 0], classes, "score").slice(0, 3)).toEqual(CLASS_COLORS.moderate);
    expect(cellColor([0, 0, 0, 1], classes, "score").slice(0, 3)).toEqual(CLASS_COLORS.strong);
  });
  it("names classes by marker", () => {
    expect(classLabel("negative", "er")).toBe("ER−");
    expect(classLabel("negative", "pr")).toBe("PR−");
    expect(classLabel("strong", "pr")).toBe("сильн.");
    expect(classLabel("strong", "pr", true)).toBe("сильные");
    expect(classLabel("negative", "ki67")).toBe("Ki-67−");
    expect(classLabel("2+", "her2")).toBe("2+");
  });
  it("treats Ki-67, ER and PR as nuclear markers", () => {
    expect(["her2", "ki67", "er", "pr"].map((k) => isNuclearKind(k as never))).toEqual([false, true, true, true]);
  });
});

describe("attention of the slide-level HER2 model", () => {
  it("is one hue, stronger where the patch weighs more, and empty without weights", () => {
    const px = renderHeatmapPixels({ ...map, attention: [0.1, 1] }, "attention");
    const alphaAt = (col: number, row: number) => px.data[(row * px.width + col) * 4 + 3];
    expect(Array.from(px.data.slice(0, 3))).toEqual(ATTENTION_COLOR);
    expect(alphaAt(2, 1)).toBe(225);
    expect(alphaAt(2, 1)).toBeGreaterThan(alphaAt(0, 0));
    expect(renderHeatmapPixels(map, "attention").data.every((v) => v === 0)).toBe(true);
  });
});
