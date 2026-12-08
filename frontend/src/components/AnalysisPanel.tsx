import { CLASS_COLORS, rampColor, type HeatmapMode } from "../heatmap";
import { isActive } from "../useAnalyses";
import type { Analysis, Roi } from "../types";

const STATUS_LABEL: Record<Analysis["status"], string> = {
  queued: "в очереди",
  running: "выполняется",
  succeeded: "готово",
  failed: "ошибка",
  canceled: "отменён",
};

export interface HeatmapView {
  analysisId: string | null;
  mode: HeatmapMode;
  opacity: number;
}

const css = (rgb: number[]) => `rgb(${rgb.join(",")})`;
const percent = (p: number) => `${(p * 100).toFixed(p >= 0.995 || p < 0.005 ? 0 : 1)}%`;

function time(iso: string): string {
  return new Date(iso).toLocaleString("ru-RU", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
}

function Progress({ a }: { a: Analysis }) {
  const known = a.patches_total != null && a.patches_total > 0;
  return (
    <div className="progress" title={known ? `${a.patches_done} из ${a.patches_total} патчей` : undefined}>
      <div
        className={`progress-bar ${known ? "" : "indeterminate"}`}
        style={known ? { width: `${Math.round((a.progress ?? 0) * 100)}%` } : undefined}
      />
    </div>
  );
}

function Probabilities({ probs }: { probs: Record<string, number> }) {
  return (
    <ul className="probs">
      {Object.entries(probs).map(([name, p]) => (
        <li key={name}>
          <span className="probs-name">{name}</span>
          <span className="probs-track">
            <span className="probs-fill" style={{ width: `${p * 100}%`, background: css(CLASS_COLORS[name] ?? [128, 128, 128]) }} />
          </span>
          <span className="probs-value">{percent(p)}</span>
        </li>
      ))}
    </ul>
  );
}

function Legend({ mode, classes }: { mode: HeatmapMode; classes: string[] }) {
  if (mode === "score") {
    const stops = [0, 0.25, 0.5, 0.75, 1].map((t) => css(rampColor(t, classes)));
    return (
      <div className="legend">
        <span>{classes[0]}</span>
        <span className="legend-ramp" style={{ background: `linear-gradient(to right, ${stops.join(",")})` }} />
        <span>{classes[classes.length - 1]}</span>
      </div>
    );
  }
  return (
    <div className="legend">
      {classes.map((c) => (
        <span key={c} className="legend-item">
          <span className="legend-swatch" style={{ background: css(CLASS_COLORS[c] ?? [128, 128, 128]) }} />
          {c}
        </span>
      ))}
    </div>
  );
}

interface Props {
  analyses: Analysis[];
  rois: Roi[];
  view: HeatmapView;
  onView: (view: HeatmapView) => void;
  onCancel: (id: string) => void;
  onDelete: (id: string) => void;
  onFocusRoi: (roi: Roi) => void;
}

export default function AnalysisPanel({ analyses, rois, view, onView, onCancel, onDelete, onFocusRoi }: Props) {
  const shown = analyses.find((a) => a.id === view.analysisId);
  return (
    <section className="analyses">
      <h3>Анализы ({analyses.length})</h3>
      {analyses.length === 0 && <p className="muted small">Запустите HER2 для ROI кнопкой «HER2» в списке выше.</p>}

      {shown?.result && (
        <div className="heatmap-controls">
          <div className="tools">
            <button className={view.mode === "class" ? "active" : ""} onClick={() => onView({ ...view, mode: "class" })}>
              Класс
            </button>
            <button className={view.mode === "score" ? "active" : ""} onClick={() => onView({ ...view, mode: "score" })}>
              Балл
            </button>
          </div>
          <label className="small">
            Прозрачность карты
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={view.opacity}
              onChange={(e) => onView({ ...view, opacity: Number(e.target.value) })}
            />
          </label>
          <Legend mode={view.mode} classes={Object.keys(shown.result.probabilities)} />
        </div>
      )}

      <ul className="analysis-list">
        {analyses.map((a) => {
          const roi = rois.find((r) => r.id === a.roi_id);
          const outdated = roi && roi.version !== a.roi_version;
          return (
            <li key={a.id} className={a.id === view.analysisId ? "selected" : ""}>
              <div className="analysis-head">
                {roi ? (
                  <button className="link" onClick={() => onFocusRoi(roi)} title="Показать ROI">
                    {a.roi_name || "ROI"}
                  </button>
                ) : (
                  <span className="muted" title="ROI удалена">{a.roi_name || "ROI"} (удалена)</span>
                )}
                <span className={`status status-${a.status}`}>{STATUS_LABEL[a.status]}</span>
              </div>
              <div className="muted small">
                HER2 · {time(a.created_at)}
                {outdated && " · ROI изменена после запуска"}
              </div>

              {isActive(a) && (
                <>
                  <Progress a={a} />
                  <div className="analysis-actions">
                    <span className="muted small">
                      {a.patches_total != null
                        ? `${a.patches_done} / ${a.patches_total} патчей`
                        : a.status === "running"
                          ? "поиск ткани в ROI…"
                          : "ожидает воркер"}
                    </span>
                    <button className="link danger" disabled={a.cancel_requested} onClick={() => onCancel(a.id)}>
                      {a.cancel_requested ? "Отменяется…" : "Отменить"}
                    </button>
                  </div>
                </>
              )}

              {a.status === "failed" && <div className="error small">{a.error ?? "Неизвестная ошибка"}</div>}

              {a.result && (
                <>
                  <div className="score">
                    HER2 <strong>{a.result.score}</strong>
                  </div>
                  <Probabilities probs={a.result.probabilities} />
                  <div className="muted small">
                    {a.result.patch_count.toLocaleString("ru-RU")} патчей · модель {a.result.model_version}
                  </div>
                </>
              )}

              {!isActive(a) && (
                <div className="analysis-actions">
                  {a.result && (
                    <button
                      className="link"
                      onClick={() => onView({ ...view, analysisId: a.id === view.analysisId ? null : a.id })}
                    >
                      {a.id === view.analysisId ? "Скрыть карту" : "Показать карту"}
                    </button>
                  )}
                  <button className="link danger" onClick={() => onDelete(a.id)}>Удалить</button>
                </div>
              )}
            </li>
          );
        })}
      </ul>
      {analyses.some((a) => a.result) && (
        <p className="muted small">Оценка модели — вспомогательная, не заменяет заключение патолога.</p>
      )}
    </section>
  );
}
