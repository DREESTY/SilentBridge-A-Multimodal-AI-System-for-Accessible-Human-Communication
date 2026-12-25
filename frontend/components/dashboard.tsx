"use client";

import { ArrowRight, Trash2 } from "lucide-react";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { toast } from "sonner";
import { HistoryPanel } from "@/components/history-panel";
import { Button } from "@/components/ui/button";
import { Card, CardTitle } from "@/components/ui/card";
import { Dialog } from "@/components/ui/dialog";
import { Loading, LoadError } from "@/components/ui/feedback";
import { Switch } from "@/components/ui/switch";
import { useResource } from "@/hooks/use-resource";
import { readPreferences, writePreferences } from "@/lib/client";
import { HISTORY_EVENT } from "@/lib/history";
import { MODALITY, NAV } from "@/lib/site";
import { cn } from "@/lib/utils";
import { api } from "@/services/api";
import type { ModelStatus } from "@/types/api";

const ACTIONS: Record<string, string> = {
  "/translate": "Sign one word at a time and build a message",
  "/lip-reading": "Get text from a silent video",
  "/multimodal": "Use signing, lips and speech together",
  "/converse": "Write speech down, or speak typed text",
  "/learn": "Watch signs and practise them",
};

const STATES: Record<ModelStatus["state"], { text: string; color: string }> = {
  ready: { text: "Ready", color: "bg-good" },
  not_trained: { text: "Not trained yet", color: "bg-warn" },
  checkpoint_missing: { text: "Not installed", color: "bg-warn" },
  disabled: { text: "Off", color: "bg-muted" },
};
const KINDS = { trained_here: "Trained for SilentBridge", pretrained: "Pretrained", rule_based: "Comparison method" };

export function Dashboard() {
  return (
    <div className="grid gap-6">
      <ul className="grid gap-4 sm:grid-cols-2 xl:grid-cols-6">
        {NAV.filter((n) => ACTIONS[n.href]).map(({ href, label, icon: Icon }, i) => (
          <li key={href} className={i < 2 ? "xl:col-span-3" : "xl:col-span-2"}>
            <Link
              href={href}
              className={cn(
                "group flex h-full min-h-32 flex-col justify-between gap-5 rounded-2xl p-5",
                i < 2 ? "bg-[#0b5563] text-white hover:bg-[#0d6475]" : "bg-panel hover:bg-line/60",
              )}
            >
              <span className="flex items-start justify-between">
                <Icon aria-hidden className="size-8" strokeWidth={1.8} />
                <ArrowRight aria-hidden className="size-6 transition-transform group-hover:translate-x-1" />
              </span>
              <span>
                <span className="block text-xl font-bold">{label}</span>
                <span className={i < 2 ? "text-white/85" : "text-muted"}>{ACTIONS[href]}</span>
              </span>
            </Link>
          </li>
        ))}
      </ul>
      <div className="grid items-start gap-6 lg:grid-cols-2">
        <HistoryPanel title="Recent activity" limit={6} />
        <Status />
      </div>
      <Usage />
    </div>
  );
}

function Status() {
  const models = useResource(api.models);
  const health = useResource(api.health);
  return (
    <Card>
      <CardTitle
        aside={
          health.data && (
            <span className="text-muted">Server {health.data.status === "ok" ? "running normally" : "running without its database"}</span>
          )
        }
      >
        System status
      </CardTitle>
      {models.error ? (
        <LoadError error={models.error} retry={() => { models.reload(); health.reload(); }} />
      ) : !models.data ? (
        <Loading label="Checking models" />
      ) : (
        <ul className="divide-y">
          {models.data.map((m) => (
            <li key={m.task} className="grid grid-cols-[minmax(0,1fr)_auto] gap-x-4 py-3">
              <span className="font-semibold">{m.label}</span>
              <span className="flex items-center gap-2">
                <span aria-hidden className={cn("size-2.5 rounded-full", STATES[m.state].color)} />
                {STATES[m.state].text}
              </span>
              <span className="col-span-2 text-muted">{m.state === "ready" && m.kind ? `${KINDS[m.kind]}. ` : ""}{m.detail}</span>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}

function Usage() {
  const usage = useResource(api.usage);
  const [save, setSave] = useState(true);
  const [confirming, setConfirming] = useState(false);
  // eslint-disable-next-line react-hooks/set-state-in-effect
  useEffect(() => setSave(readPreferences().saveHistory), []);
  const reload = usage.reload;
  useEffect(() => {
    window.addEventListener(HISTORY_EVENT, reload);
    return () => window.removeEventListener(HISTORY_EVENT, reload);
  }, [reload]);

  const erase = useCallback(async () => {
    try {
      await api.eraseHistory();
      window.dispatchEvent(new Event(HISTORY_EVENT));
      toast.success("Your saved text and practice scores were deleted");
      setConfirming(false);
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "Your data couldn't be deleted.");
    }
  }, []);

  const stats = [
    ["Signs recognised", usage.data?.sign, MODALITY.sign.color],
    ["Lip readings saved", usage.data?.lip, MODALITY.lip.color],
    ["Speech written down", usage.data?.speech, MODALITY.speech.color],
    ["Combined results", usage.data?.fusion, MODALITY.fusion.color],
    ["Practice attempts", usage.data?.practice, "var(--ink)"],
  ] as const;

  return (
    <Card>
      <CardTitle>Your use on this browser</CardTitle>
      {usage.error ? (
        <LoadError error={usage.error} retry={usage.reload} />
      ) : (
        <dl className="grid grid-cols-2 gap-5 sm:grid-cols-3 lg:grid-cols-5">
          {stats.map(([label, value, color]) => (
            <div key={label} className="flex flex-col-reverse">
              <dt className="text-muted">{label}</dt>
              <dd className="text-4xl font-bold tabular-nums" style={{ color }}>{usage.data ? (value ?? 0) : "–"}</dd>
            </div>
          ))}
        </dl>
      )}
      <div className="mt-6 flex flex-wrap items-center justify-between gap-3 border-t pt-4">
        <Switch
          id="save-history"
          label="Save recognised text"
          checked={save}
          onChange={(value) => { setSave(value); writePreferences({ saveHistory: value }); }}
        />
        <Dialog
          open={confirming}
          onOpenChange={setConfirming}
          title="Delete your saved data?"
          description="This removes all recognised text and practice scores for this browser. It can't be undone."
          trigger={<Button variant="outline"><Trash2 aria-hidden /> Delete my data</Button>}
        >
          <div className="flex flex-wrap gap-3">
            <Button variant="danger" onClick={erase}>Delete everything</Button>
            <Button variant="outline" onClick={() => setConfirming(false)}>Keep it</Button>
          </div>
        </Dialog>
      </div>
    </Card>
  );
}
