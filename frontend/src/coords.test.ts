import { describe, expect, it } from "vitest";
import { isValidRing, rectangleCorners, roiToShape, shapeToRoi, type ViewerFrame } from "./coords";

const frame: ViewerFrame = { viewer_offset_x: 1000, viewer_offset_y: 2000, viewer_width: 500, viewer_height: 400 };

describe("shapeToRoi", () => {
  it("adds the bounds offset to get level-0 coordinates", () => {
    const roi = shapeToRoi({ type: "RECTANGLE", geometry: { x: 10, y: 20, w: 100, h: 50 } }, frame);
    expect(roi.kind).toBe("rectangle");
    expect(roi.geometry.coordinates[0]).toEqual([
      [1010, 2020], [1110, 2020], [1110, 2070], [1010, 2070], [1010, 2020],
    ]);
  });

  it("clamps points to the image and turns a clipped rectangle into a polygon", () => {
    const roi = shapeToRoi({ type: "RECTANGLE", geometry: { x: -10, y: 350, w: 100, h: 100 } }, frame);
    expect(roi.kind).toBe("polygon");
    expect(roi.geometry.coordinates[0][0]).toEqual([1000, 2350]);
    expect(roi.geometry.coordinates[0][2]).toEqual([1090, 2400]);
  });

  it("keeps polygons as polygons", () => {
    const roi = shapeToRoi({ type: "POLYGON", geometry: { points: [[0, 0], [10, 0], [5, 8]] } }, frame);
    expect(roi.kind).toBe("polygon");
    expect(roi.geometry.coordinates[0]).toHaveLength(4);
  });
});

describe("isValidRing", () => {
  const ring = (pts: number[][]) =>
    shapeToRoi({ type: "POLYGON", geometry: { points: pts } }, frame).geometry.coordinates[0];

  it("accepts a normal polygon", () => {
    expect(isValidRing(ring([[0, 0], [10, 0], [5, 8]]))).toBe(true);
  });

  it("rejects duplicate, collinear and missing points", () => {
    expect(isValidRing(ring([[1, 1], [1, 1], [5, 5]]))).toBe(false);
    expect(isValidRing(ring([[0, 0], [5, 5], [10, 10]]))).toBe(false);
    expect(isValidRing(ring([undefined as unknown as number[]]))).toBe(false);
  });
});

describe("rotated rectangles", () => {
  it("rotates corners around the centre", () => {
    const c = rectangleCorners({ x: 0, y: 0, w: 20, h: 10, rot: Math.PI / 2 });
    // Centre (10, 5); TL (-10,-5) rotated 90° clockwise in y-down -> (5,-10).
    expect(c[0][0]).toBeCloseTo(15);
    expect(c[0][1]).toBeCloseTo(-5);
  });

  it("round-trips through the ROI format", () => {
    const geometry = { x: 100, y: 120, w: 80, h: 40, rot: 0.3 };
    const roi = shapeToRoi({ type: "RECTANGLE", geometry }, frame);
    const back = roiToShape(roi.kind, roi.geometry, frame);
    expect(back.type).toBe("RECTANGLE");
    const g = back.geometry as typeof geometry;
    expect(g.x).toBeCloseTo(geometry.x, 1);
    expect(g.y).toBeCloseTo(geometry.y, 1);
    expect(g.w).toBeCloseTo(geometry.w, 1);
    expect(g.h).toBeCloseTo(geometry.h, 1);
    expect(g.rot).toBeCloseTo(geometry.rot, 3);
  });

  it("restores an axis-aligned rectangle without rotation", () => {
    const roi = shapeToRoi({ type: "RECTANGLE", geometry: { x: 1, y: 2, w: 3, h: 4 } }, frame);
    const back = roiToShape(roi.kind, roi.geometry, frame);
    expect(back.geometry).toEqual({ x: 1, y: 2, w: 3, h: 4, bounds: { minX: 1, minY: 2, maxX: 4, maxY: 6 } });
  });
});
