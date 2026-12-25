"use client";

import { History } from "lucide-react";
import { useCallback, useEffect } from "react";
import { Card, CardTitle } from "@/components/ui/card";
import { Empty, Loading, LoadError } from "@/components/ui/feedback";
import { useResource } from "@/hooks/use-resource";
import { HISTORY_EVENT } from "@/lib/history";
import { MODALITY } from "@/lib/site";
import { percent, relativeTime } from "@/lib/utils";
import { api } from "@/services/api";
import type { Modality } from "@/types/api";

export function HistoryPanel({ modality, title, limit = 8 }: { modality?: Modality; title: string; limit?: number }) {
  const load = useCallback(() => api.history({ modality, limit }), [modality, limit]);
  const { data, error, loading, reload } = useResource(load);

  useEffect(() => {
    window.addEventListener(HISTORY_EVENT, reload);
    return () => window.removeEventListener(HISTORY_EVENT, reload);
  }, [reload]);

  return (
    <Card>
      <CardTitle>{title}</CardTitle>
      {error ? (
        <LoadError error={error} retry={reload} />
      ) : !data && loading ? (
        <Loading label="Loading history" />
      ) : data && data.items.length > 0 ? (
        <ul className="divide-y">
          {data.items.map((item) => {
            const { icon: Icon, label, color } = MODALITY[item.modality];
            return (
              <li key={item.id} className="flex items-center gap-3 py-3">
                <Icon aria-label={label} className="size-5 shrink-0" style={{ color }} />
                <span className="min-w-0 flex-1 font-medium break-words">{item.text}</span>
                <span className="shrink-0 text-right text-sm text-muted tabular-nums">
                  {item.confidence != null && <>{percent(item.confidence)} · </>}
                  {relativeTime(item.created_at)}
                </span>
              </li>
            );
          })}
        </ul>
      ) : (
        <Empty icon={History} title="Nothing here yet">
          Text you recognise is listed here. Video and audio are never saved.
        </Empty>
      )}
    </Card>
  );
}
