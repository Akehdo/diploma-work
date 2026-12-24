import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { Analysis, AnalysisKind } from "./types";

const POLL_MS = 1500;

export const isActive = (a: Analysis) => a.status === "queued" || a.status === "running";

/** Analyses of a slide, newest first; polled while any of them is queued or running. */
export function useAnalyses(slideId: string, onError: (message: string) => void) {
  const [analyses, setAnalyses] = useState<Analysis[]>([]);
  const errorRef = useRef(onError);
  errorRef.current = onError;

  const refresh = useCallback(async () => {
    try {
      const list = await api.listAnalyses(slideId);
      setAnalyses(list.sort((a, b) => b.created_at.localeCompare(a.created_at)));
    } catch (e) {
      errorRef.current((e as Error).message);
    }
  }, [slideId]);

  useEffect(() => {
    setAnalyses([]);
    refresh();
  }, [refresh]);

  const polling = analyses.some(isActive);
  useEffect(() => {
    if (!polling) return;
    const timer = window.setInterval(refresh, POLL_MS);
    return () => window.clearInterval(timer);
  }, [polling, refresh]);

  const upsert = (a: Analysis) =>
    setAnalyses((list) => [a, ...list.filter((x) => x.id !== a.id)].sort((x, y) => y.created_at.localeCompare(x.created_at)));

  const run = async <T,>(action: () => Promise<T>): Promise<T | undefined> => {
    try {
      return await action();
    } catch (e) {
      errorRef.current((e as Error).message);
      return undefined;
    }
  };

  return {
    analyses,
    start: (roiId: string, kind: AnalysisKind = "her2") => run(async () => upsert(await api.createAnalysis(roiId, kind))),
    cancel: (id: string) => run(async () => upsert(await api.cancelAnalysis(id))),
    remove: (id: string) =>
      run(async () => {
        await api.deleteAnalysis(id);
        setAnalyses((list) => list.filter((a) => a.id !== id));
      }),
  };
}
