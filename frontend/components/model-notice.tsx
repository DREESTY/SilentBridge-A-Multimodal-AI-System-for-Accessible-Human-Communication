"use client";

import { useCallback } from "react";
import { LoadError, Notice } from "@/components/ui/feedback";
import { useResource } from "@/hooks/use-resource";
import { api } from "@/services/api";
import type { ModelStatus } from "@/types/api";

/** Tells people up front when a page's model can't run. Silent when all is well. */
export function ModelNotice({ task }: { task: ModelStatus["task"] }) {
  const load = useCallback(() => api.models().then((all) => all.find((m) => m.task === task) ?? null), [task]);
  const { data, error, reload } = useResource(load);
  if (error)
    return (
      <div className="mb-6">
        <LoadError error={error} retry={reload} />
      </div>
    );
  if (!data || data.state === "ready") return null;
  return (
    <Notice
      tone="warn"
      className="mb-6"
      title={data.state === "not_trained" ? `${data.label} hasn't been trained yet` : `${data.label} isn't available on this server`}
    >
      {data.detail}
    </Notice>
  );
}
