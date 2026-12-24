import { useEffect, useRef, useState } from "react";
import OpenSeadragon from "openseadragon";
import {
  createOSDAnnotator,
  type DrawingStyle,
  type ImageAnnotation,
  type OpenSeadragonAnnotator,
} from "@annotorious/openseadragon";
import { api } from "../api";
import { formatArea, isValidRing, roiToShape, shapeToRoi, type Shape } from "../coords";
import { heatmapDataUrl, heatmapPlacement } from "../heatmap";
import { isActive, useAnalyses } from "../useAnalyses";
import { ROI_LABELS, roiStyle } from "../roiLabels";
import AnalysisPanel, { type HeatmapView } from "./AnalysisPanel";
import type { Roi, RoiLabel, RoiReview, Slide } from "../types";

type Tool = "pan" | "rectangle" | "polygon";


function toAnnotation(roi: Roi, slide: Slide): ImageAnnotation {
  return {
    id: roi.id,
    bodies: [],
    target: { annotation: roi.id, selector: roiToShape(roi.kind, roi.geometry, slide) as never },
  };
}

export default function SlideViewer({ slideId }: { slideId: string }) {
  const container = useRef<HTMLDivElement>(null);
  const annoRef = useRef<OpenSeadragonAnnotator | null>(null);
  const viewerRef = useRef<OpenSeadragon.Viewer | null>(null);
  const overlayRef = useRef<HTMLImageElement | null>(null);
  const [slide, setSlide] = useState<Slide | null>(null);
  const [rois, setRois] = useState<Roi[]>([]);
  const [tool, setTool] = useState<Tool>("pan");
  const [error, setError] = useState<string | null>(null);
  const [cursor, setCursor] = useState<[number, number] | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [view, setView] = useState<HeatmapView>({ analysisId: null, mode: "class", opacity: 0.6 });
  const { analyses, start, cancel, remove: removeAnalysis } = useAnalyses(slideId, setError);

  // Annotorious id -> server ROI id. A new shape keeps its temporary
  // Annotorious id; the promise lets an edit made before the first save
  // finishes wait for the server id.
  const serverIds = useRef(new Map<string, Promise<string>>());
  // Shapes removed by our own code: their deleteAnnotation event is skipped.
  const removing = useRef(new Set<string>());
  const roisRef = useRef<Roi[]>([]);
  roisRef.current = rois;
  // Colour by label; a fresh shape still has its temporary id and gets the
  // default ("analysis") style until the server returns.
  const styleOf = (a: ImageAnnotation): DrawingStyle => roiStyle(roisRef.current.find((r) => r.id === a.id));

  useEffect(() => {
    api.getSlide(slideId).then(setSlide).catch((e) => setError(e.message));
  }, [slideId]);

  // Viewer + annotator lifecycle, once per slide.
  useEffect(() => {
    if (!slide || !container.current) return;
    let disposed = false;
    const ids = serverIds.current;
    ids.clear();

    const viewer = OpenSeadragon({
      element: container.current,
      tileSources: api.dziUrl(slide.id),
      showNavigator: true,
      navigatorPosition: "BOTTOM_RIGHT",
      showNavigationControl: false,
      maxZoomPixelRatio: 2,
      gestureSettingsMouse: { clickToZoom: false, dblClickToZoom: true },
    });
    const anno = createOSDAnnotator(viewer, { drawingEnabled: false, drawingMode: "drag", style: styleOf });
    annoRef.current = anno;
    viewerRef.current = viewer;

    const fail = (e: unknown) => !disposed && setError((e as Error).message);
    const upsert = (roi: Roi) =>
      setRois((list) =>
        list.some((r) => r.id === roi.id) ? list.map((r) => (r.id === roi.id ? roi : r)) : [...list, roi],
      );

    api
      .listRois(slide.id)
      .then((list) => {
        if (disposed) return;
        setRois(list);
        list.forEach((r) => ids.set(r.id, Promise.resolve(r.id)));
        anno.setAnnotations(list.map((r) => toAnnotation(r, slide)));
      })
      .catch(fail);

    anno.on("createAnnotation", (a) => {
      const payload = { name: "", ...shapeToRoi(a.target.selector as unknown as Shape, slide) };
      if (!isValidRing(payload.geometry.coordinates[0])) {
        // Degenerate shape (e.g. a stray click): drop it without a server call.
        removing.current.add(a.id);
        anno.removeAnnotation(a.id);
        return;
      }
      const saved = api.createRoi(slide.id, payload).then((roi) => {
        upsert(roi);
        return roi.id;
      });
      ids.set(a.id, saved);
      saved.catch((e) => {
        ids.delete(a.id);
        removing.current.add(a.id);
        anno.removeAnnotation(a.id);
        fail(e);
      });
    });

    anno.on("updateAnnotation", async (a) => {
      try {
        const id = await ids.get(a.id);
        if (!id) return;
        const name = roisRef.current.find((r) => r.id === id)?.name ?? "";
        const geometry = shapeToRoi(a.target.selector as unknown as Shape, slide);
        if (!isValidRing(geometry.geometry.coordinates[0])) return;
        upsert(await api.updateRoi(id, { name, ...geometry }));
      } catch (e) {
        fail(e);
      }
    });

    anno.on("deleteAnnotation", async (a) => {
      if (removing.current.delete(a.id)) return;
      try {
        const id = await ids.get(a.id);
        ids.delete(a.id);
        if (!id) return;
        await api.deleteRoi(id);
        setRois((list) => list.filter((r) => r.id !== id));
      } catch (e) {
        fail(e);
      }
    });

    anno.on("selectionChanged", (sel) => {
      const first = sel[0];
      if (!first) return setSelected(null);
      ids.get(first.id)?.then((id) => !disposed && setSelected(id), () => undefined);
    });

    // Level-0 coordinates under the cursor (useful to check the mapping).
    let frame = 0;
    const tracker = new OpenSeadragon.MouseTracker({
      element: viewer.element,
      moveHandler: (event) => {
        const position = (event as unknown as { position: OpenSeadragon.Point }).position;
        cancelAnimationFrame(frame);
        frame = requestAnimationFrame(() => {
          const image = viewer.viewport.viewerElementToImageCoordinates(position);
          const x = image.x + slide.viewer_offset_x;
          const y = image.y + slide.viewer_offset_y;
          setCursor(x >= 0 && y >= 0 && x <= slide.width && y <= slide.height ? [x, y] : null);
        });
      },
      leaveHandler: () => setCursor(null),
    });

    return () => {
      disposed = true;
      cancelAnimationFrame(frame);
      tracker.destroy();
      anno.destroy();
      viewer.destroy();
      annoRef.current = null;
      viewerRef.current = null;
      overlayRef.current = null;
    };
  }, [slide]);

  // Prediction map of the chosen analysis: an <img> overlay pinned to the
  // slide (an overlay, not a second world item, keeps OSD in single-image
  // mode for the cursor readout and Annotorious).
  const hasResult = Boolean(analyses.find((a) => a.id === view.analysisId)?.result);
  const opacityRef = useRef(view.opacity);
  opacityRef.current = view.opacity;
  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || !slide || !view.analysisId || !hasResult) return;
    let disposed = false;
    const img = document.createElement("img");
    img.className = "heatmap-overlay";
    img.alt = "";
    img.style.opacity = String(opacityRef.current);
    api
      .getHeatmap(view.analysisId)
      .then((heatmap) => {
        if (disposed) return;
        const p = heatmapPlacement(heatmap, slide.viewer_width);
        img.src = heatmapDataUrl(heatmap, view.mode);
        viewer.addOverlay({ element: img, location: new OpenSeadragon.Rect(p.x, p.y, p.width, p.height) });
        overlayRef.current = img;
      })
      .catch((e) => !disposed && setError((e as Error).message));
    return () => {
      disposed = true;
      viewer.removeOverlay(img);
      overlayRef.current = null;
    };
  }, [slide, view.analysisId, view.mode, hasResult]);

  useEffect(() => {
    if (overlayRef.current) overlayRef.current.style.opacity = String(view.opacity);
  }, [view.opacity]);

  // The map of a deleted analysis disappears with it.
  useEffect(() => {
    if (view.analysisId && !analyses.some((a) => a.id === view.analysisId)) setView((v) => ({ ...v, analysisId: null }));
  }, [analyses, view.analysisId]);

  // Re-apply the style function when a label or review status changes.
  const styleKey = rois.map((r) => `${r.id}:${r.label}:${r.review}`).join(",");
  useEffect(() => {
    annoRef.current?.setStyle(styleOf);
  }, [styleKey]); // eslint-disable-line react-hooks/exhaustive-deps

  // Drawing tool.
  useEffect(() => {
    const anno = annoRef.current;
    if (!anno) return;
    if (tool === "pan") {
      anno.cancelDrawing();
      anno.setDrawingEnabled(false);
      return;
    }
    anno.setDrawingTool(tool);
    anno.setDrawingMode(tool === "rectangle" ? "drag" : "click");
    anno.setDrawingEnabled(true);
  }, [tool, slide]);

  // Keyboard shortcuts: V / R / P switch tools.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.ctrlKey || e.metaKey || e.altKey) return;
      const next = ({ v: "pan", r: "rectangle", p: "polygon" } as Record<string, Tool>)[e.key.toLowerCase()];
      if (next) setTool(next);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  /** Annotorious id of a ROI (a fresh shape still has its temporary id). */
  const annotationIdOf = async (roiId: string): Promise<string | undefined> => {
    for (const [annoId, idPromise] of serverIds.current) {
      if ((await idPromise.catch(() => null)) === roiId) return annoId;
    }
    return undefined;
  };

  const focusRoi = async (roi: Roi) => {
    setSelected(roi.id);
    const annoId = await annotationIdOf(roi.id);
    if (annoId) annoRef.current?.fitBounds(annoId, { padding: 80 });
  };

  const rename = async (roi: Roi, name: string) => {
    if (name === roi.name) return;
    try {
      const updated = await api.updateRoi(roi.id, { name, kind: roi.kind, geometry: roi.geometry });
      setRois((list) => list.map((r) => (r.id === roi.id ? updated : r)));
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const patchRoi = async (roi: Roi, changes: { label?: RoiLabel; review?: RoiReview }) => {
    try {
      const updated = await api.updateRoi(roi.id, { name: roi.name, kind: roi.kind, geometry: roi.geometry, ...changes });
      setRois((list) => list.map((r) => (r.id === roi.id ? updated : r)));
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const drafts = rois.filter((r) => r.review === "draft");
  const verifyAll = async () => {
    if (!window.confirm(`Подтвердить все черновики (${drafts.length})? Проверьте их на слайде перед этим.`)) return;
    for (const roi of drafts) await patchRoi(roi, { review: "verified" });
  };
  const countOf = (label: RoiLabel) => rois.filter((r) => r.label === label).length;

  const remove = async (roi: Roi) => {
    const annoId = await annotationIdOf(roi.id);
    if (annoId) {
      removing.current.add(annoId);
      serverIds.current.delete(annoId);
      annoRef.current?.removeAnnotation(annoId);
    }
    try {
      await api.deleteRoi(roi.id);
      setRois((list) => list.filter((r) => r.id !== roi.id));
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <main className="viewer-page">
      <aside className="panel">
        <a href="#/" className="link">← Все слайды</a>
        {slide && (
          <>
            <h2 title={slide.original_filename}>{slide.name}</h2>
            <dl className="meta">
              <dt>Размер</dt>
              <dd>{slide.width.toLocaleString("ru-RU")} × {slide.height.toLocaleString("ru-RU")} px</dd>
              <dt>Сканер</dt>
              <dd>{slide.vendor}</dd>
              <dt>Разрешение</dt>
              <dd>{slide.mpp_x ? `${slide.mpp_x.toFixed(4)} мкм/px` : "нет данных"}</dd>
              {slide.objective_power ? (
                <>
                  <dt>Объектив</dt>
                  <dd>{slide.objective_power}×</dd>
                </>
              ) : null}
            </dl>
          </>
        )}

        <div className="tools" role="toolbar">
          <button className={tool === "pan" ? "active" : ""} onClick={() => setTool("pan")} title="V">Навигация</button>
          <button className={tool === "rectangle" ? "active" : ""} onClick={() => setTool("rectangle")} title="R">Прямоугольник</button>
          <button className={tool === "polygon" ? "active" : ""} onClick={() => setTool("polygon")} title="P">Полигон</button>
        </div>
        <p className="muted small">
          {tool === "rectangle" && "Зажмите и тяните, чтобы выделить область."}
          {tool === "polygon" && "Кликайте по вершинам; клик по первой точке замыкает контур."}
          {tool === "pan" && "Клик по ROI выделяет её для редактирования."}
        </p>

        {error && (
          <div className="error" role="alert">
            {error} <button className="link" onClick={() => setError(null)}>×</button>
          </div>
        )}

        <h3>ROI ({rois.length})</h3>
        {rois.length === 0 && <p className="muted small">Пока нет областей.</p>}
        {(countOf("tumor") > 0 || countOf("non_tumor") > 0) && (
          <p className="muted small">
            Разметка: опухоль {countOf("tumor")}, не опухоль {countOf("non_tumor")}
            {drafts.length > 0 && (
              <>
                {" "}· черновиков {drafts.length}{" "}
                <button className="link" onClick={verifyAll}>Подтвердить все</button>
              </>
            )}
          </p>
        )}
        <ul className="roi-list">
          {rois.map((roi, i) => (
            <li key={roi.id} className={roi.id === selected ? "selected" : ""}>
              <span className="roi-swatch" style={{ background: ROI_LABELS[roi.label].color }} />
              <input
                defaultValue={roi.name}
                placeholder={`ROI ${i + 1}`}
                onBlur={(e) => rename(roi, e.target.value.trim())}
                onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
              />
              <select
                value={roi.label}
                onChange={(e) => patchRoi(roi, { label: e.target.value as RoiLabel })}
                title="Назначение области"
              >
                {(Object.keys(ROI_LABELS) as RoiLabel[]).map((l) => (
                  <option key={l} value={l}>{ROI_LABELS[l].title}</option>
                ))}
              </select>
              <div className="roi-actions">
                <button className="link" onClick={() => focusRoi(roi)}>Показать</button>
                {roi.label === "analysis" && (
                  <button
                    className="link"
                    disabled={analyses.some((a) => a.roi_id === roi.id && isActive(a))}
                    onClick={() => start(roi.id)}
                    title="Оценить HER2 в этой ROI"
                  >
                    HER2
                  </button>
                )}
                {roi.label === "analysis" && (
                  <button
                    className="link"
                    disabled={analyses.some((a) => a.roi_id === roi.id && isActive(a))}
                    onClick={() => start(roi.id, "ki67")}
                    title="Посчитать Ki-67+ и Ki-67− ядра в этой ROI"
                  >
                    Ki-67
                  </button>
                )}
                {roi.label === "analysis" &&
                  (["er", "pr"] as const).map((kind) => (
                    <button
                      key={kind}
                      className="link"
                      disabled={analyses.some((a) => a.roi_id === roi.id && isActive(a))}
                      onClick={() => start(roi.id, kind)}
                      title={`Оценить ${kind.toUpperCase()} по шкале Allred: доля и интенсивность окрашенных ядер`}
                    >
                      {kind.toUpperCase()}
                    </button>
                  ))}
                {roi.review === "draft" && (
                  <button className="link" onClick={() => patchRoi(roi, { review: "verified" })} title="Разметка проверена">
                    Подтвердить
                  </button>
                )}
                <button className="link danger" onClick={() => remove(roi)}>Удалить</button>
              </div>
              <div className="muted small">
                {roi.review === "draft" && <span className="draft-badge">черновик{roi.author ? ` · ${roi.author}` : ""}</span>}
                {roi.kind === "rectangle" ? "прямоугольник" : "полигон"} · {formatArea(roi.area_um2, roi.area_px)} · v{roi.version}
              </div>
            </li>
          ))}
        </ul>

        <AnalysisPanel
          analyses={analyses}
          rois={rois}
          view={view}
          onView={setView}
          onCancel={cancel}
          onDelete={removeAnalysis}
          onFocusRoi={focusRoi}
        />
      </aside>

      <section className="viewer-wrap">
        <div ref={container} className={`viewer ${tool !== "pan" ? "drawing" : ""}`} />
        <div className="statusbar">
          {cursor ? `level 0: x ${Math.round(cursor[0])}, y ${Math.round(cursor[1])}` : " "}
        </div>
      </section>
    </main>
  );
}
