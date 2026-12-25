"use client";

import { Dices, GraduationCap, Hand, Search, TrendingUp } from "lucide-react";
import { useDeferredValue, useState } from "react";
import { Practice } from "@/components/practice";
import { Button } from "@/components/ui/button";
import { Card, CardTitle } from "@/components/ui/card";
import { Empty, Loading, LoadError } from "@/components/ui/feedback";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useResource } from "@/hooks/use-resource";
import { cn, relativeTime } from "@/lib/utils";
import { api } from "@/services/api";
import type { VocabularyItem } from "@/types/api";

export function Learn() {
  const vocabulary = useResource(api.vocabulary);
  const progress = useResource(api.progress);
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState<string | null>(null);
  const [selected, setSelected] = useState<VocabularyItem | null>(null);
  const search = useDeferredValue(query.trim().toLowerCase());

  if (vocabulary.error) return <LoadError error={vocabulary.error} retry={vocabulary.reload} />;
  if (!vocabulary.data) return <Loading label="Loading signs" />;

  const { items, categories } = vocabulary.data;
  const best = new Map(progress.data?.progress.map((p) => [p.sign_id, p.best_score]));
  const shown = items.filter(
    (item) => (!category || item.category === category) && item.label.toLowerCase().includes(search),
  );
  const random = () => {
    const pool = (category ? shown : items).filter((i) => i.evaluable && i.id !== selected?.id);
    setSelected(pool[Math.floor(Math.random() * pool.length)] ?? null);
  };

  if (selected)
    return (
      <Practice
        key={selected.id}
        sign={selected}
        best={best.get(selected.id) ?? null}
        onBack={() => setSelected(null)}
        onRandom={random}
        onScored={progress.reload}
      />
    );

  return (
    <Tabs defaultValue="signs">
      <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
        <TabsList aria-label="Learning section">
          <TabsTrigger value="signs"><Hand aria-hidden /> Signs</TabsTrigger>
          <TabsTrigger value="progress"><TrendingUp aria-hidden /> My progress</TabsTrigger>
        </TabsList>
        <Button onClick={random}><Dices aria-hidden /> Practise a random sign</Button>
      </div>
      <TabsContent value="signs">
        <label className="relative block">
          <span className="sr-only">Search signs</span>
          <Search aria-hidden className="absolute top-1/2 left-4 size-5 -translate-y-1/2 text-muted" />
          <input
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder={`Search ${items.length} signs`}
            className="min-h-13 w-full rounded-xl border border-line bg-bg pr-4 pl-12 text-lg placeholder:text-muted"
          />
        </label>
        <div role="group" aria-label="Category" className="my-4 flex flex-wrap gap-2">
          {[null, ...categories].map((name) => (
            <button
              key={name ?? "all"}
              type="button"
              aria-pressed={category === name}
              onClick={() => setCategory(name)}
              className={cn(
                "min-h-11 rounded-full px-4 font-medium",
                category === name ? "bg-brand text-on-brand" : "bg-panel hover:bg-line/60",
              )}
            >
              {name ?? "All"}
            </button>
          ))}
        </div>
        <p role="status" className="mb-3 text-muted">{shown.length} {shown.length === 1 ? "sign" : "signs"}</p>
        {shown.length === 0 ? (
          <Empty icon={Search} title="No matching signs">Try another word, or choose “All” to search every category.</Empty>
        ) : (
          <ul className="grid gap-x-6 sm:grid-cols-2 lg:grid-cols-3">
            {shown.map((item) => (
              <li key={item.id} className="border-b">
                <button
                  type="button"
                  onClick={() => setSelected(item)}
                  className="flex min-h-14 w-full items-center gap-3 rounded-lg px-2 text-left hover:bg-panel"
                >
                  <span className="min-w-0 flex-1 text-lg font-semibold break-words">{item.label}</span>
                  <span className="shrink-0 text-sm text-muted">
                    {best.has(item.id) ? `Best ${Math.round(best.get(item.id)!)}` : item.hands === 2 ? "Two hands" : "One hand"}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </TabsContent>
      <TabsContent value="progress">
        {progress.error ? (
          <LoadError error={progress.error} retry={progress.reload} />
        ) : !progress.data ? (
          <Loading label="Loading progress" />
        ) : progress.data.signs_practised === 0 ? (
          <Card>
            <Empty icon={GraduationCap} title="No practice yet">Practise a sign and your best scores are kept here for this browser.</Empty>
          </Card>
        ) : (
          <div className="grid gap-6 lg:grid-cols-2">
            <Card className="lg:col-span-2">
              <p className="text-xl">
                <strong className="text-4xl">{progress.data.signs_passed}</strong> of {progress.data.signs_practised} practised
                signs passed, from a vocabulary of {progress.data.vocabulary_size}.
              </p>
            </Card>
            <Card>
              <CardTitle>Best scores</CardTitle>
              <ul className="divide-y">
                {progress.data.progress.map((row) => (
                  <li key={row.sign_id}>
                    <button
                      type="button"
                      onClick={() => setSelected(items.find((i) => i.id === row.sign_id) ?? null)}
                      className="flex min-h-12 w-full items-center justify-between gap-3 rounded-lg px-1 text-left hover:bg-panel"
                    >
                      <span className="font-semibold">{row.label}</span>
                      <span className="text-muted tabular-nums">{Math.round(row.best_score)} · {row.attempts} {row.attempts === 1 ? "try" : "tries"}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </Card>
            <Card>
              <CardTitle>Recent attempts</CardTitle>
              <ul className="divide-y">
                {progress.data.recent.slice(0, 12).map((row, i) => (
                  <li key={i} className="flex min-h-12 items-center justify-between gap-3">
                    <span>{row.label}</span>
                    <span className="text-muted tabular-nums">{Math.round(row.score)} · {relativeTime(row.created_at)}</span>
                  </li>
                ))}
              </ul>
            </Card>
          </div>
        )}
      </TabsContent>
    </Tabs>
  );
}
