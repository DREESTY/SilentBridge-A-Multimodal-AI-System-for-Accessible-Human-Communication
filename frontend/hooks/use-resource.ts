"use client";

import { useCallback, useEffect, useState } from "react";

export interface Resource<T> {
  data: T | null;
  error: Error | null;
  loading: boolean;
  reload: () => void;
}

/** Load once on mount, with an explicit retry. `load` must be a stable function. */
export function useResource<T>(load: () => Promise<T>): Resource<T> {
  const [version, setVersion] = useState(0);
  const [result, setResult] = useState<{ data: T | null; error: Error | null; version: number }>({
    data: null,
    error: null,
    version: -1,
  });

  useEffect(() => {
    let current = true;
    load().then(
      (data) => current && setResult({ data, error: null, version }),
      (error: unknown) =>
        current &&
        setResult((old) => ({
          data: old.data,
          error: error instanceof Error ? error : new Error("Something went wrong."),
          version,
        })),
    );
    return () => {
      current = false;
    };
  }, [load, version]);

  const reload = useCallback(() => setVersion((v) => v + 1), []);
  return { data: result.data, error: result.error, loading: result.version !== version, reload };
}
