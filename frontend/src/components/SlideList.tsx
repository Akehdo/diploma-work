import { useCallback, useEffect, useRef, useState } from "react";
import { api, uploadSlide } from "../api";
import type { LibraryEntry, Slide } from "../types";

const ACCEPT = ".svs,.tif,.tiff,.ndpi,.scn,.svslide,.bif,.dcm,.zip";

function formatBytes(bytes: number): string {
  const units = ["Б", "КБ", "МБ", "ГБ"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(unit ? 1 : 0)} ${units[unit]}`;
}

interface UploadState {
  name: string;
  progress: number;
  processing: boolean;
  abort: () => void;
}

export default function SlideList() {
  const [slides, setSlides] = useState<Slide[]>([]);
  const [library, setLibrary] = useState<LibraryEntry[] | null>(null);
  const [upload, setUpload] = useState<UploadState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busyPath, setBusyPath] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  const refresh = useCallback(() => {
    api.listSlides().then(setSlides).catch((e) => setError(e.message));
  }, []);
  useEffect(refresh, [refresh]);

  const onFile = (file: File | undefined) => {
    if (!file) return;
    setError(null);
    const { promise, abort } = uploadSlide(file, (progress) =>
      setUpload((u) => u && { ...u, progress, processing: progress >= 1 }),
    );
    setUpload({ name: file.name, progress: 0, processing: false, abort });
    promise
      .then(refresh)
      .catch((e) => setError(`Загрузка ${file.name}: ${e.message}`))
      .finally(() => {
        setUpload(null);
        if (fileInput.current) fileInput.current.value = "";
      });
  };

  const toggleLibrary = () => {
    if (library) return setLibrary(null);
    api.listLibrary().then(setLibrary).catch((e) => setError(e.message));
  };

  const importEntry = async (path: string) => {
    setBusyPath(path);
    setError(null);
    try {
      await api.importSlide(path);
      setLibrary(await api.listLibrary());
      refresh();
    } catch (e) {
      setError(`Импорт ${path}: ${(e as Error).message}`);
    } finally {
      setBusyPath(null);
    }
  };

  const remove = async (slide: Slide) => {
    const note = slide.source === "library" ? " Исходный файл в data/ останется." : "";
    if (!confirm(`Удалить слайд «${slide.name}» и его ROI?${note}`)) return;
    try {
      await api.deleteSlide(slide.id);
      refresh();
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <main className="page">
      <section className="toolbar">
        <h1>Слайды</h1>
        <div className="spacer" />
        <button onClick={toggleLibrary}>{library ? "Скрыть библиотеку" : "Из библиотеки сервера"}</button>
        <button className="primary" disabled={!!upload} onClick={() => fileInput.current?.click()}>
          Загрузить WSI
        </button>
        <input ref={fileInput} type="file" accept={ACCEPT} hidden onChange={(e) => onFile(e.target.files?.[0])} />
      </section>
      <p className="muted hint">
        SVS, TIFF, NDPI и другие однофайловые форматы загружаются как есть. MRXS загружается zip-архивом
        (файл .mrxs вместе с папкой) или регистрируется из библиотеки сервера.
      </p>

      {error && (
        <div className="error" role="alert">
          {error} <button className="link" onClick={() => setError(null)}>×</button>
        </div>
      )}

      {upload && (
        <div className="upload">
          <span>{upload.processing ? `Обработка ${upload.name}…` : `Загрузка ${upload.name}`}</span>
          <progress value={upload.progress} max={1} />
          <span>{Math.round(upload.progress * 100)}%</span>
          {!upload.processing && <button onClick={upload.abort}>Отмена</button>}
        </div>
      )}

      {library && (
        <section className="library">
          <h2>Библиотека сервера</h2>
          {library.length === 0 && <p className="muted">В папке библиотеки нет слайдов.</p>}
          <ul>
            {library.map((entry) => (
              <li key={entry.path}>
                <code>{entry.path}</code>
                {entry.registered ? (
                  <span className="muted">добавлен</span>
                ) : (
                  <button disabled={busyPath !== null} onClick={() => importEntry(entry.path)}>
                    {busyPath === entry.path ? "Открываю…" : "Добавить"}
                  </button>
                )}
              </li>
            ))}
          </ul>
        </section>
      )}

      {slides.length === 0 && !upload && <p className="muted">Слайдов пока нет.</p>}
      <section className="grid">
        {slides.map((s) => (
          <article key={s.id} className="card">
            <a href={`#/slides/${s.id}`} className="thumb">
              <img src={api.thumbnailUrl(s.id)} alt={s.name} loading="lazy" />
            </a>
            <div className="card-body">
              <a href={`#/slides/${s.id}`} className="card-title">{s.name}</a>
              <div className="muted small">
                {s.width.toLocaleString("ru-RU")} × {s.height.toLocaleString("ru-RU")} px · {s.vendor}
                {s.mpp_x ? ` · ${s.mpp_x.toFixed(3)} мкм/px` : ""}
              </div>
              <div className="muted small">
                {s.source === "library" ? "библиотека" : formatBytes(s.size_bytes)} · ROI: {s.roi_count}
              </div>
            </div>
            <button className="link danger" onClick={() => remove(s)} title="Удалить">Удалить</button>
          </article>
        ))}
      </section>
    </main>
  );
}
