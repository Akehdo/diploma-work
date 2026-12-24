import { attentionColor, CLASS_COLORS, classLabel, isNuclearKind, rampColor, tumorColor, type HeatmapMode } from "../heatmap";
import { isActive } from "../useAnalyses";
import type { Analysis, AnalysisResult, Roi } from "../types";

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
const rgba = ([r, g, b, a]: number[]) => `rgba(${r},${g},${b},${(a / 255).toFixed(2)})`;
const count = (n: number) => n.toLocaleString("ru-RU");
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

const KIND_LABEL: Record<Analysis["kind"], string> = { her2: "HER2", ki67: "Ki-67", er: "ER", pr: "PR" };

/** Bars per class; `threshold` marks the share a class needs to set the score. */
function Probabilities({
  probs,
  threshold,
  kind,
}: {
  probs: Record<string, number>;
  threshold?: number;
  kind?: Analysis["kind"];
}) {
  return (
    <ul className="probs">
      {Object.entries(probs).map(([name, p]) => (
        <li key={name}>
          <span className="probs-name">{classLabel(name, kind)}</span>
          <span className="probs-track">
            <span className="probs-fill" style={{ width: `${p * 100}%`, background: css(CLASS_COLORS[name] ?? [128, 128, 128]) }} />
            {threshold != null && <span className="probs-threshold" style={{ left: `${threshold * 100}%` }} />}
          </span>
          <span className="probs-value">{percent(p)}</span>
        </li>
      ))}
    </ul>
  );
}

function Legend({
  mode,
  classes,
  tumor,
  kind,
}: {
  mode: HeatmapMode;
  classes: string[];
  tumor: boolean;
  kind?: Analysis["kind"];
}) {
  const label = (c: string) => classLabel(c, kind, true);
  if (mode === "nuclei") {
    return (
      <div className="legend">
        {classes.map((c) => (
          <span key={c} className="legend-item">
            <span className="legend-swatch legend-ring" style={{ borderColor: css(CLASS_COLORS[c] ?? [128, 128, 128]) }} />
            {label(c)}
          </span>
        ))}
        <span className="muted">приблизьте слайд, чтобы видеть отдельные ядра</span>
      </div>
    );
  }
  if (mode === "tumor") {
    return (
      <div className="legend">
        <span>не опухоль</span>
        <span
          className="legend-ramp"
          style={{ background: `linear-gradient(to right, ${rgba(tumorColor(0))}, ${rgba(tumorColor(1))})` }}
        />
        <span>опухоль</span>
      </div>
    );
  }
  if (mode === "attention") {
    const stops = [0, 0.25, 0.5, 0.75, 1].map((t) => rgba(attentionColor(t)));
    return (
      <div className="legend">
        <span>вес меньше</span>
        <span className="legend-ramp" style={{ background: `linear-gradient(to right, ${stops.join(",")})` }} />
        <span>больше</span>
      </div>
    );
  }
  const faded = tumor && <span className="muted">бледные клетки — не опухоль, в балл не входят</span>;
  if (mode === "score") {
    const stops = [0, 0.25, 0.5, 0.75, 1].map((t) => css(rampColor(t, classes)));
    return (
      <div className="legend">
        <span>{kind === "ki67" ? "0 %" : kind === "er" || kind === "pr" ? "H-score 0" : classes[0]}</span>
        <span className="legend-ramp" style={{ background: `linear-gradient(to right, ${stops.join(",")})` }} />
        <span>{kind === "ki67" ? "100 % Ki-67+" : kind === "er" || kind === "pr" ? "300" : classes[classes.length - 1]}</span>
        {faded}
      </div>
    );
  }
  return (
    <div className="legend">
      {classes.map((c) => (
        <span key={c} className="legend-item">
          <span className="legend-swatch" style={{ background: css(CLASS_COLORS[c] ?? [128, 128, 128]) }} />
          {label(c)}
        </span>
      ))}
      {faded}
    </div>
  );
}

/** The worker's errors a user can act on, in Russian; the rest as they are. */
function errorText(error: string | null): string {
  if (!error) return "Неизвестная ошибка";
  if (error.includes("surgical ink")) return "Во всей области хирургическая краска, считать нечего. Выделите чистую ткань.";
  if (error.includes("No nuclei were found")) return "В области не найдено ядер. Выделите участок с клетками.";
  if (error.includes("no tissue patches")) return "В области нет ткани. Выделите участок с тканью.";
  return error;
}

function InkNote({ r }: { r: AnalysisResult }) {
  if (!r.ink_patches) return null;
  return (
    <div className="muted small">
      Пропущено патчей с хирургической краской: {count(r.ink_patches)} из {count(r.patch_count)}
    </div>
  );
}

/** Below this many patches (about 1.6 mm² of tissue) the slide-level model gets less accurate, see README. */
const MIN_MIL_PATCHES = 100;

/** Which patches the score was computed on. */
function Basis({ r }: { r: AnalysisResult }) {
  const rule = r.min_share != null ? ` · правило ${Math.round(r.min_share * 100)} %` : "";
  switch (r.basis) {
    case "tumor":
      return (
        <div className="muted small">
          Опухолевых патчей: {count(r.counted_patches ?? 0)} из {count(r.patch_count)}
          {rule}
        </div>
      );
    case "no_tumor":
      return <div className="warning small">Модель опухоли не нашла опухоль в ROI — балл по всей ткани{rule}</div>;
    case "attention":
      return (
        <>
          <div className="muted small">
            Один балл на всю область, участки взвешивает модель
            {!!r.ink_patches && ` · пропущено патчей с хирургической краской: ${count(r.ink_patches)}`}
          </div>
          {(r.counted_patches ?? 0) < MIN_MIL_PATCHES && (
            <div className="warning small">Область маленькая, балл менее надёжен — выделите больше ткани</div>
          )}
        </>
      );
    case "all":
      return <div className="muted small">Модели опухоли нет — балл по всем патчам ткани{rule}</div>;
    default:
      return null;
  }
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
  const hasTumor = (a?: Analysis) => !!a?.result?.tumor_model_version;
  const hasAttention = (a?: Analysis) => a?.result?.basis === "attention";
  const isNuclear = (a?: Analysis) => isNuclearKind(a?.kind);
  // Modes that make sense for the analysis; the first is where a new map opens.
  const modesOf = (a?: Analysis): [HeatmapMode, string][] =>
    a?.kind === "ki67"
      ? [["nuclei", "Ядра"], ["score", "Индекс"]]
      : isNuclear(a)
        ? [["nuclei", "Ядра"], ["score", "H-score"]]
        : [
            ["class", "Класс"],
            ["score", "Балл"],
            ...(hasTumor(a) ? [["tumor", "Опухоль"] as [HeatmapMode, string]] : []),
            ...(hasAttention(a) ? [["attention", "Внимание"] as [HeatmapMode, string]] : []),
          ];
  const show = (a: Analysis) => {
    const modes = modesOf(a).map(([m]) => m);
    onView({
      ...view,
      analysisId: a.id === view.analysisId ? null : a.id,
      mode: modes.includes(view.mode) && !(isNuclear(a) && view.mode === "score") ? view.mode : modes[0],
    });
  };
  return (
    <section className="analyses">
      <h3>Анализы ({analyses.length})</h3>
      {analyses.length === 0 && (
        <p className="muted small">Запустите анализ ROI кнопкой «HER2», «Ki-67», «ER» или «PR» в списке выше.</p>
      )}

      {shown?.result && (
        <div className="heatmap-controls">
          <div className="tools">
            {modesOf(shown).map(([mode, title]) => (
              <button key={mode} className={view.mode === mode ? "active" : ""} onClick={() => onView({ ...view, mode })}>
                {title}
              </button>
            ))}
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
          <Legend
            mode={view.mode}
            classes={Object.keys(shown.result.probabilities)}
            tumor={hasTumor(shown)}
            kind={shown.kind}
          />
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
                {KIND_LABEL[a.kind] ?? a.kind} · {time(a.created_at)}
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

              {a.status === "failed" && <div className="error small">{errorText(a.error)}</div>}

              {a.result && a.kind === "ki67" && (
                <>
                  <div className="score">
                    Ki-67 <strong>{a.result.score}</strong>
                  </div>
                  {a.result.nuclei && (
                    <div className="muted small">
                      Ядер: {count(a.result.nuclei.positive ?? 0)} Ki-67+ из{" "}
                      {count(Object.values(a.result.nuclei).reduce((s, n) => s + n, 0))}
                    </div>
                  )}
                  <Probabilities probs={a.result.probabilities} kind={a.kind} />
                  <InkNote r={a.result} />
                  <div className="muted small">
                    {count(a.result.patch_count)} патчей · модель {a.result.model_version}
                  </div>
                </>
              )}

              {a.result && (a.kind === "er" || a.kind === "pr") && (
                <>
                  <div className="score">
                    {KIND_LABEL[a.kind]}{" "}
                    <strong>{a.result.allred ? `Allred ${a.result.allred.total}/8` : a.result.score}</strong>
                    {a.result.allred && (
                      <span className={a.result.allred.status === "positive" ? "" : "muted"}>
                        {" "}
                        · {a.result.allred.status === "positive" ? "положительный" : "отрицательный"}
                      </span>
                    )}
                  </div>
                  {a.result.allred && (
                    <div className="muted small">
                      PS {a.result.allred.proportion_score} + IS {a.result.allred.intensity_score}
                      {a.result.index != null && ` · окрашено ${percent(a.result.index)} ядер`}
                      {a.result.nuclei &&
                        ` (${count(Object.values(a.result.nuclei).reduce((s, n) => s + n, 0))} всего)`}
                    </div>
                  )}
                  <Probabilities probs={a.result.probabilities} kind={a.kind} />
                  <InkNote r={a.result} />
                  <div className="muted small">
                    {count(a.result.patch_count)} патчей · детектор {a.result.model_version}
                  </div>
                </>
              )}

              {a.result && !isNuclear(a) && (
                <>
                  <div className="score">
                    HER2 <strong>{a.result.score}</strong>
                  </div>
                  <Basis r={a.result} />
                  {a.result.class_shares ? (
                    <>
                      <div className="muted small">Доля патчей по классам</div>
                      <Probabilities probs={a.result.class_shares} threshold={a.result.min_share ?? undefined} />
                    </>
                  ) : (
                    <>
                      {hasAttention(a) && <div className="muted small">Вероятность балла</div>}
                      <Probabilities probs={a.result.probabilities} />
                    </>
                  )}
                  <div className="muted small">
                    {count(a.result.patch_count)} патчей · модель {a.result.model_version}
                    {a.result.tumor_model_version && ` · опухоль ${a.result.tumor_model_version}`}
                  </div>
                </>
              )}

              {!isActive(a) && (
                <div className="analysis-actions">
                  {a.result && (
                    <button
                      className="link"
                      onClick={() => show(a)}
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
