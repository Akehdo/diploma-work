import type { Analysis, AnalysisKind, Heatmap, LibraryEntry, Roi, RoiInput, Slide } from "./types";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) throw new ApiError(res.status, await errorMessage(res));
  return (res.status === 204 ? undefined : await res.json()) as T;
}

async function errorMessage(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) return body.detail.map((d: { msg: string }) => d.msg).join("; ");
  } catch {
    /* not JSON */
  }
  return `${res.status} ${res.statusText}`;
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  listSlides: () => request<Slide[]>("/api/slides"),
  getSlide: (id: string) => request<Slide>(`/api/slides/${id}`),
  deleteSlide: (id: string) => request<void>(`/api/slides/${id}`, { method: "DELETE" }),
  listLibrary: () => request<LibraryEntry[]>("/api/library"),
  importSlide: (path: string) => request<Slide>("/api/slides/import", json("POST", { path })),

  listRois: (slideId: string) => request<Roi[]>(`/api/slides/${slideId}/rois`),
  createRoi: (slideId: string, roi: RoiInput) =>
    request<Roi>(`/api/slides/${slideId}/rois`, json("POST", roi)),
  updateRoi: (id: string, roi: RoiInput) => request<Roi>(`/api/rois/${id}`, json("PUT", roi)),
  deleteRoi: (id: string) => request<void>(`/api/rois/${id}`, { method: "DELETE" }),

  createAnalysis: (roiId: string, kind: AnalysisKind = "her2") =>
    request<Analysis>(`/api/rois/${roiId}/analyses`, json("POST", { kind })),
  listAnalyses: (slideId: string) =>
    request<Analysis[]>(`/api/analyses?slide_id=${encodeURIComponent(slideId)}`),
  cancelAnalysis: (id: string) => request<Analysis>(`/api/analyses/${id}/cancel`, { method: "POST" }),
  deleteAnalysis: (id: string) => request<void>(`/api/analyses/${id}`, { method: "DELETE" }),
  getHeatmap: (id: string) => request<Heatmap>(`/api/analyses/${id}/heatmap`),

  dziUrl: (slideId: string) => `/api/slides/${slideId}/image.dzi`,
  thumbnailUrl: (slideId: string) => `/api/slides/${slideId}/thumbnail.jpg`,
};

/**
 * Streams the file as the raw request body. XHR is used instead of fetch
 * because fetch has no upload progress events.
 */
export function uploadSlide(
  file: File,
  onProgress: (fraction: number) => void,
): { promise: Promise<Slide>; abort: () => void } {
  const xhr = new XMLHttpRequest();
  const promise = new Promise<Slide>((resolve, reject) => {
    xhr.open("POST", `/api/slides?filename=${encodeURIComponent(file.name)}`);
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => {
      let body: { detail?: unknown } = {};
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        /* not JSON */
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as Slide);
      else reject(new ApiError(xhr.status, typeof body.detail === "string" ? body.detail : `${xhr.status}`));
    };
    xhr.onerror = () => reject(new ApiError(0, "Network error"));
    xhr.onabort = () => reject(new ApiError(0, "Upload cancelled"));
    xhr.send(file);
  });
  return { promise, abort: () => xhr.abort() };
}
