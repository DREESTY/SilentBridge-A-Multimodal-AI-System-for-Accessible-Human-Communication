"use client";

import { FlaskConical } from "lucide-react";
import { Bars, Heatmap, LineChart } from "@/components/charts";
import { Card, CardTitle } from "@/components/ui/card";
import { Badge, Empty, Loading, LoadError, Notice } from "@/components/ui/feedback";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useResource } from "@/hooks/use-resource";
import { percent } from "@/lib/utils";
import { api } from "@/services/api";
import type { Comparison, ModelReport } from "@/types/api";

const HEADINGS: Record<string, string> = {
  accuracy: "Accuracy",
  top5_accuracy: "Top 5",
  macro_precision: "Precision",
  macro_recall: "Recall",
  macro_f1: "Macro F1",
  latency_ms_p50: "Latency",
  wer: "WER",
  cer: "CER",
  wer_greedy: "WER, greedy",
  sentence_accuracy: "Exact sentences",
  single_word_accuracy: "Single words",
  loss: "CTC loss",
};

const show = (metric: string, value: number | null) =>
  value == null ? "–" : metric.startsWith("latency") ? `${value.toFixed(1)} ms` : metric === "loss" ? value.toFixed(2) : percent(value, 1);

export function Insights() {
  const metrics = useResource(api.metrics);
  const comparison = useResource(api.comparison);
  if (metrics.error) return <LoadError error={metrics.error} retry={metrics.reload} />;
  if (!metrics.data) return <Loading label="Loading results" />;
  const of = (task: string) => metrics.data!.models.filter((m) => m.task === task);
  const table = (task: string) => comparison.data?.find((c) => c.task === task);

  return (
    <Tabs defaultValue="sign">
      <TabsList aria-label="Task" className="mb-6">
        <TabsTrigger value="sign">Signs</TabsTrigger>
        <TabsTrigger value="lip">Lip reading</TabsTrigger>
        <TabsTrigger value="fusion">Fusion</TabsTrigger>
        <TabsTrigger value="models">All models</TabsTrigger>
      </TabsList>
      <TabsContent value="sign" className="grid gap-6"><SignInsights models={of("sign")} table={table("sign")} /></TabsContent>
      <TabsContent value="lip" className="grid gap-6"><LipInsights models={of("lip")} table={table("lip")} /></TabsContent>
      <TabsContent value="fusion" className="grid gap-6"><FusionInsights model={of("fusion")[0]} /></TabsContent>
      <TabsContent value="models"><ModelList models={metrics.data.models} practice={metrics.data.practice} /></TabsContent>
    </Tabs>
  );
}

const Untrained = ({ what }: { what: string }) => (
  <Card>
    <Empty icon={FlaskConical} title={`${what} hasn't been trained yet`}>
      Results appear here after a training run finishes and its evaluation is recorded.
    </Empty>
  </Card>
);

function ResultTable({ table }: { table?: Comparison }) {
  if (!table) return null;
  return (
    <Card>
      <CardTitle>Every result</CardTitle>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[44rem] text-left tabular-nums">
          <thead>
            <tr className="border-b">
              <th scope="col" className="py-2 pr-4">Model</th>
              <th scope="col" className="py-2 pr-4">Tested on</th>
              {table.metrics.map((m) => <th scope="col" key={m} className="py-2 pr-4 text-right">{HEADINGS[m] ?? m}</th>)}
            </tr>
          </thead>
          <tbody>
            {table.rows.map((row) => (
              <tr key={row.name + row.protocol} className="border-b last:border-0">
                <th scope="row" className="py-2.5 pr-4 font-semibold">{shortName(row.name)}{row.serving && <span className="font-normal text-muted"> · in use</span>}</th>
                <td className="py-2.5 pr-4 text-muted">{row.protocol}</td>
                {table.metrics.map((m) => <td key={m} className="py-2.5 pr-4 text-right">{show(m, row.values[m] ?? null)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

const NAMES: Record<string, string> = {
  "sign-random-forest": "Random forest",
  "sign-bilstm": "BiLSTM",
  "sign-transformer": "Transformer",
  "lip-cnn-bilstm": "CNN + BiLSTM",
  "lip-conv3d-transformer": "3D CNN + Transformer",
  "lip-cnn-bilstm-words": "CNN + BiLSTM, fine-tuned",
  "lip-conv3d-transformer-words": "3D CNN + Transformer, fine-tuned",
  "fusion-shared-words": "Shared-word fusion",
};
const shortName = (name: string) => NAMES[name.replace(/-official$/, "")] ?? name;

function Curves({ models, metric, label, invert }: { models: ModelReport[]; metric: string; label: string; invert?: boolean }) {
  const trained = models.filter((m) => m.history.length > 1);
  if (trained.length === 0) return null;
  return (
    <Card>
      <CardTitle>Training history</CardTitle>
      <div className="grid gap-8 lg:grid-cols-2">
        {trained.map((m) => (
          <div key={m.name} className="grid min-w-0 gap-6">
            <LineChart
              title={`${shortName(m.name)}: loss`}
              format={(v) => v.toFixed(1)}
              series={[
                { name: "Training", color: "var(--sign)", values: m.history.map((h) => h.train_loss!) },
                { name: "Validation", color: "var(--lip)", values: m.history.map((h) => h.val_loss!) },
              ]}
            />
            <LineChart
              title={`${shortName(m.name)}: ${label}`}
              max={invert ? undefined : 1}
              format={(v) => percent(v)}
              series={[{ name: label, color: "var(--brand)", values: m.history.map((h) => h[metric]!) }]}
            />
          </div>
        ))}
      </div>
    </Card>
  );
}

function SignInsights({ models, table }: { models: ModelReport[]; table?: Comparison }) {
  const confusion = useResource(api.confusion);
  if (models.length === 0) return <Untrained what="Sign recognition" />;
  const strict = models.filter((m) => m.dataset.includes("take-disjoint"));
  const official = models.filter((m) => !m.dataset.includes("take-disjoint"));
  const bars = (list: ModelReport[], view = "test") =>
    list.map((m) => {
      const test = (m.metrics[view] ?? m.metrics.test) as { accuracy: number; accuracy_ci95?: [number, number] };
      return { label: shortName(m.name), value: test.accuracy, low: test.accuracy_ci95?.[0], high: test.accuracy_ci95?.[1], color: "var(--sign)", note: m.serving ? "in use" : undefined };
    });
  return (
    <>
      <Card>
        <CardTitle>How often the first guess is right</CardTitle>
        <p className="mb-6 max-w-3xl text-muted">
          INCLUDE&apos;s published test list shares recording sessions with its training list: 92% of test clips have a
          near-identical take in training. The take-disjoint split removes that overlap. “Webcam view” also crops the
          picture to head and chest, as a laptop camera would, so it is the best guide to real use. Lines show 95%
          intervals.
        </p>
        <div className="grid gap-8 md:grid-cols-2 xl:grid-cols-3">
          {strict.length > 0 && <Bars title="No overlap, webcam view" bars={bars(strict, "webcam")} format={(v) => percent(v, 1)} />}
          {strict.length > 0 && <Bars title="No overlap, as filmed" bars={bars(strict)} format={(v) => percent(v, 1)} />}
          {official.length > 0 && <Bars title="Published split, as filmed" bars={bars(official)} format={(v) => percent(v, 1)} />}
        </div>
      </Card>
      <ResultTable table={table} />
      <Curves models={strict} metric="val_accuracy" label="validation accuracy" />
      {confusion.data ? (
        <Card>
          <CardTitle>Where signs get confused</CardTitle>
          <Heatmap labels={confusion.data.labels} matrix={confusion.data.matrix} />
          <h3 className="mt-6 mb-2 font-semibold">Most common mix-ups</h3>
          <ul className="grid gap-x-8 gap-y-1 sm:grid-cols-2">
            {confusion.data.most_confused.map((c) => (
              <li key={c.actual + c.predicted} className="flex justify-between gap-3">
                <span>{c.actual} read as {c.predicted}</span>
                <span className="shrink-0 text-muted tabular-nums">{c.count} of {c.of}</span>
              </li>
            ))}
          </ul>
        </Card>
      ) : null}
    </>
  );
}

function LipInsights({ models, table }: { models: ModelReport[]; table?: Comparison }) {
  if (models.length === 0) return <Untrained what="Lip reading" />;
  const bars = (split: string, metric: "wer" | "cer") =>
    models.map((m) => {
      const s = m.metrics[split] as Record<string, number> & { wer_ci95?: [number, number] };
      return {
        label: shortName(m.name),
        value: s[metric]!,
        color: "var(--lip)",
        low: metric === "wer" ? s.wer_ci95?.[0] : undefined,
        high: metric === "wer" ? s.wer_ci95?.[1] : undefined,
        note: m.serving ? "in use" : undefined,
      };
    });
  return (
    <>
      <Card>
        <CardTitle>Known speakers are far easier than new ones</CardTitle>
        <p className="mb-6 max-w-3xl text-muted">
          Lower is better. Word error rate counts wrong, missing and extra words. A new user is a new speaker, so the
          right-hand charts are the ones to expect in practice.
        </p>
        <div className="grid gap-8 md:grid-cols-2">
          <Bars title="Word error rate, known speakers" bars={bars("test_seen", "wer")} format={(v) => percent(v, 1)} />
          <Bars title="Word error rate, new speakers" bars={bars("test_unseen", "wer")} format={(v) => percent(v, 1)} />
          <Bars title="Character error rate, known speakers" bars={bars("test_seen", "cer")} format={(v) => percent(v, 1)} />
          <Bars title="Character error rate, new speakers" bars={bars("test_unseen", "cer")} format={(v) => percent(v, 1)} />
        </div>
      </Card>
      <VideoConditions model={models.find((m) => m.serving) ?? models[0]!} />
      <ResultTable table={table} />
      <Curves models={models} metric="val_wer" label="validation word error rate" invert />
    </>
  );
}

const VIDEO: Record<string, string> = {
  clean: "Original video",
  low_frame_rate: "Half the frame rate",
  unsteady: "Unsteady picture",
  blurred: "Out of focus",
  dark: "Dark room",
  far_away: "Far from the camera",
};

function VideoConditions({ model }: { model: ModelReport }) {
  const conditions = model.metrics.conditions as Record<string, Record<string, number>> | undefined;
  if (!conditions) return null;
  const bars = (speakers: string) =>
    Object.entries(VIDEO).map(([key, label]) => ({ label, value: conditions[speakers]![key]!, color: "var(--lip)" }));
  return (
    <Card>
      <CardTitle>When the video is poor</CardTitle>
      <p className="mb-6 max-w-3xl text-muted">
        Word error rate of the model in use on 200 test videos per chart, after degrading them artificially.
      </p>
      <div className="grid gap-8 md:grid-cols-2">
        <Bars title="Known speakers" bars={bars("test_seen")} format={(v) => percent(v, 1)} />
        <Bars title="New speakers" bars={bars("test_unseen")} format={(v) => percent(v, 1)} />
      </div>
    </Card>
  );
}

const CONDITIONS: Record<string, string> = {
  clean: "Both clear",
  sign_degraded: "Signing degraded",
  lip_degraded: "Lips degraded",
  both_degraded: "Both degraded",
  sign_missing: "No signing",
  lip_missing: "No lip video",
};
const METHODS: Record<string, string> = {
  sign_only: "Signing only",
  lip_only: "Lips only",
  decision_equal: "Equal pooling",
  decision_weighted: "Weighted pooling",
  feature_concat: "Feature fusion",
  attention_gate: "Attention gate",
};

function FusionInsights({ model }: { model?: ModelReport }) {
  if (!model) return <Untrained what="Fusion" />;
  const conditions = model.metrics.conditions as Record<string, Record<string, { accuracy: number; ci95: [number, number] }>>;
  const test = model.metrics.test as Record<string, number>;
  const color = (m: string) => (m === "sign_only" ? "var(--sign)" : m === "lip_only" ? "var(--lip)" : "var(--speech)");
  return (
    <>
      <Notice title="An experiment on four words, not on natural signing">
        No public dataset records ISL together with lip video. Each test pairs a real sign clip with a real lip clip of
        the same word (red, green, blue or white) from different people. There are {test.sign_clips} test sign clips, so
        the intervals are wide.
      </Notice>
      <Card>
        <CardTitle>Does combining help?</CardTitle>
        <div className="grid gap-x-10 gap-y-9 md:grid-cols-2 xl:grid-cols-3">
          {Object.entries(conditions).map(([name, methods]) => (
            <Bars
              key={name}
              title={CONDITIONS[name] ?? name}
              format={(v) => percent(v, 1)}
              bars={Object.entries(methods).map(([m, r]) => ({ label: METHODS[m] ?? m, value: r.accuracy, low: r.ci95[0], high: r.ci95[1], color: color(m) }))}
            />
          ))}
        </div>
        <p className="mt-6 border-t pt-4 text-muted">
          In use: {model.architecture}, chosen on validation data. When the two inputs were different words, the
          disagreement was flagged in {percent(test.conflict_flagged_when_mismatched)} of tests, against{" "}
          {percent(test.conflict_flagged_when_matched)} false alarms on matching pairs.
        </p>
      </Card>
    </>
  );
}

function ModelList({ models, practice }: { models: ModelReport[]; practice: Record<string, number> }) {
  if (models.length === 0) return <Untrained what="Any model" />;
  return (
    <div className="grid gap-6">
      <div className="grid gap-6 lg:grid-cols-2">
        {models.map((m) => (
          <Card key={m.name}>
            <CardTitle aside={<Badge>{m.serving ? "In use" : m.available ? "Installed" : "Results only"}</Badge>}>{shortName(m.name)}</CardTitle>
            <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-6 gap-y-1.5">
              <dt className="text-muted">Version</dt><dd>{m.version}</dd>
              <dt className="text-muted">Architecture</dt><dd>{m.architecture}</dd>
              <dt className="text-muted">Data</dt><dd>{m.dataset}</dd>
              <dt className="text-muted">Trained</dt><dd>{new Date(m.trained_at).toLocaleDateString()}{m.training_seconds ? `, ${Math.round(m.training_seconds / 60)} min on CPU` : ""}</dd>
              {m.parameters && <><dt className="text-muted">Parameters</dt><dd>{(m.parameters / 1e6).toFixed(2)} million</dd></>}
            </dl>
          </Card>
        ))}
      </div>
      <Card>
        <CardTitle>Practice scoring</CardTitle>
        <p className="text-muted">
          On {practice.samples} held-out recordings, performing the right sign scored a median of{" "}
          {practice.median_score_right_sign}, against {practice.median_score_wrong_sign} for a wrong one (AUC{" "}
          {practice.auc_right_vs_wrong_sign?.toFixed(2)}). {practice.evaluable_signs} signs can be scored reliably.
        </p>
      </Card>
    </div>
  );
}
