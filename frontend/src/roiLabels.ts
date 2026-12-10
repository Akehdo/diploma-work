import type { DrawingStyle } from "@annotorious/openseadragon";
import type { Roi, RoiLabel } from "./types";

export const ROI_LABELS: Record<RoiLabel, { title: string; color: `#${string}` }> = {
  analysis: { title: "Анализ", color: "#1e88e5" },
  tumor: { title: "Опухоль", color: "#d81b60" },
  non_tumor: { title: "Не опухоль", color: "#2e7d32" },
};

/** Drafts are drawn fainter than reviewed regions. */
export function roiStyle(roi: Pick<Roi, "label" | "review"> | undefined): DrawingStyle {
  const color = ROI_LABELS[roi?.label ?? "analysis"].color;
  const draft = roi?.review === "draft";
  return {
    fill: color,
    fillOpacity: draft ? 0.06 : 0.14,
    stroke: color,
    strokeOpacity: draft ? 0.75 : 1,
    strokeWidth: draft ? 1.5 : 2,
  };
}
