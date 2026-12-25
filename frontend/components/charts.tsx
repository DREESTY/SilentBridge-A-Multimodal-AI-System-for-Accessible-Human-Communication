"use client";

import { useEffect, useId, useRef, useState } from "react";
import { px } from "@/lib/utils";

/** Track the rendered width so SVG text keeps its real size at any width. */
function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(560);
  useEffect(() => {
    if (!ref.current) return;
    const observer = new ResizeObserver(([entry]) => entry && setWidth(Math.max(260, entry.contentRect.width)));
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

export interface Series {
  name: string;
  color: string;
  values: number[];
}

function niceMax(value: number) {
  const power = 10 ** Math.floor(Math.log10(value || 1));
  return ([1, 1.5, 2, 3, 4, 5, 8, 10].find((m) => m * power >= value) ?? 10) * power;
}

export function LineChart({
  title,
  series,
  format,
  xLabel = "Epoch",
  max,
}: {
  title: string;
  series: Series[];
  format: (v: number) => string;
  xLabel?: string;
  max?: number;
}) {
  const [ref, width] = useWidth();
  const [hover, setHover] = useState<number | null>(null);
  const id = useId();
  const height = 240;
  const box = { left: 46, right: 14, top: 12, bottom: 34 };
  const length = Math.max(...series.map((s) => s.values.length), 2);
  const top = max ?? niceMax(Math.max(...series.flatMap((s) => s.values)));
  const x = (i: number) => px(box.left + (i / (length - 1)) * (width - box.left - box.right));
  const y = (v: number) => px(box.top + (1 - v / top) * (height - box.top - box.bottom));
  const pick = (clientX: number, target: Element) => {
    const { left } = target.getBoundingClientRect();
    const at = Math.round(((clientX - left - box.left) / (width - box.left - box.right)) * (length - 1));
    setHover(Math.min(length - 1, Math.max(0, at)));
  };

  return (
    <figure className="min-w-0">
      <figcaption id={id} className="mb-1 font-semibold">{title}</figcaption>
      {series.length > 1 && <Legend items={series} />}
      <div ref={ref} className="relative">
        <svg
          width="100%"
          height={height}
          role="img"
          aria-labelledby={id}
          tabIndex={0}
          onPointerMove={(e) => pick(e.clientX, e.currentTarget)}
          onPointerLeave={() => setHover(null)}
          onBlur={() => setHover(null)}
          onKeyDown={(e) => {
            const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
            if (!step) return;
            e.preventDefault();
            setHover((h) => Math.min(length - 1, Math.max(0, (h ?? (step > 0 ? -1 : length)) + step)));
          }}
          className="block touch-pan-y"
        >
          {[0, 0.25, 0.5, 0.75, 1].map((t) => (
            <g key={t}>
              <line x1={box.left} x2={width - box.right} y1={y(t * top)} y2={y(t * top)} stroke="var(--line)" />
              <text x={box.left - 8} y={y(t * top) + 4} textAnchor="end" fontSize="13" fill="var(--muted)">{format(t * top)}</text>
            </g>
          ))}
          <text x={box.left} y={height - 8} fontSize="13" fill="var(--muted)">1</text>
          <text x={(box.left + width - box.right) / 2} y={height - 8} textAnchor="middle" fontSize="13" fill="var(--muted)">{xLabel}</text>
          <text x={width - box.right} y={height - 8} textAnchor="end" fontSize="13" fill="var(--muted)">{length}</text>
          {series.map((s) => (
            <polyline key={s.name} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round" points={s.values.map((v, i) => `${x(i)},${y(Math.min(v, top))}`).join(" ")} />
          ))}
          {hover != null && (
            <>
              <line x1={x(hover)} x2={x(hover)} y1={box.top} y2={height - box.bottom} stroke="var(--muted)" />
              {series.map((s) => s.values[hover] != null && (
                <circle key={s.name} cx={x(hover)} cy={y(Math.min(s.values[hover], top))} r="5" fill={s.color} stroke="var(--bg)" strokeWidth="2" />
              ))}
            </>
          )}
        </svg>
        {hover != null && (
          <div
            role="status"
            className="pointer-events-none absolute top-2 z-10 rounded-lg border border-line bg-bg px-3 py-2 text-sm shadow-lg"
            style={x(hover) > width / 2 ? { right: width - x(hover) + 12 } : { left: x(hover) + 12 }}
          >
            <p className="font-semibold">{xLabel} {hover + 1}</p>
            {series.map((s) => s.values[hover] != null && (
              <p key={s.name} className="flex items-center gap-2 whitespace-nowrap">
                <span aria-hidden className="size-2.5 rounded-full" style={{ background: s.color }} /> {s.name}
                <span className="ml-auto pl-3 tabular-nums">{format(s.values[hover])}</span>
              </p>
            ))}
          </div>
        )}
      </div>
    </figure>
  );
}

export const Legend = ({ items }: { items: { name: string; color: string }[] }) => (
  <ul className="mb-1 flex flex-wrap gap-x-5 gap-y-1 text-sm">
    {items.map((item) => (
      <li key={item.name} className="flex items-center gap-2">
        <span aria-hidden className="h-0.5 w-5 rounded" style={{ background: item.color }} /> {item.name}
      </li>
    ))}
  </ul>
);

export interface Bar {
  label: string;
  value: number;
  color?: string;
  low?: number;
  high?: number;
  note?: string;
}

/** Horizontal bars with the value written at the end and an optional 95% interval. */
export function Bars({ title, bars, format, max = 1 }: { title: string; bars: Bar[]; format: (v: number) => string; max?: number }) {
  const at = (v: number) => `${Math.min(100, (v / max) * 100)}%`;
  return (
    <figure className="min-w-0">
      <figcaption className="mb-3 font-semibold">{title}</figcaption>
      <ul className="grid gap-3">
        {bars.map((bar) => (
          <li key={bar.label} title={bar.low != null ? `${bar.label}: ${format(bar.value)}, 95% interval ${format(bar.low)} to ${format(bar.high!)}` : undefined}>
            <div className="flex items-baseline justify-between gap-3">
              <span className="min-w-0">{bar.label}{bar.note && <span className="text-muted"> · {bar.note}</span>}</span>
              <span className="font-semibold tabular-nums">{format(bar.value)}</span>
            </div>
            <div className="relative mt-1 h-3 rounded-r bg-panel">
              <div className="h-full rounded-r" style={{ width: at(bar.value), background: bar.color ?? "var(--brand)" }} />
              {bar.low != null && (
                <span aria-hidden className="absolute top-1/2 h-0.5 -translate-y-1/2 bg-ink" style={{ left: at(bar.low), width: at(bar.high! - bar.low) }} />
              )}
            </div>
          </li>
        ))}
      </ul>
    </figure>
  );
}

export function Heatmap({ labels, matrix }: { labels: string[]; matrix: number[][] }) {
  const [cell, setCell] = useState<[number, number] | null>(null);
  const totals = matrix.map((row) => row.reduce((a, b) => a + b, 0));
  const share = (r: number, c: number) => (totals[r] ? matrix[r]![c]! / totals[r]! : 0);
  return (
    <div>
      <p role="status" className="mb-3 min-h-12 text-muted">
        {cell
          ? `${labels[cell[0]]} read as ${labels[cell[1]]}: ${matrix[cell[0]]![cell[1]]} of ${totals[cell[0]]} test clips (${Math.round(share(...cell) * 100)}%)`
          : "Each row is the true category. Darker cells hold more of its clips. Hover or focus a cell for the numbers."}
      </p>
      <div className="overflow-x-auto pb-2">
        <table className="border-separate border-spacing-0.5 text-sm">
          <thead>
            <tr>
              <td />
              {labels.map((label) => (
                <th key={label} scope="col" className="h-36 min-w-8 align-bottom font-normal">
                  <span className="inline-block rotate-180 whitespace-nowrap [writing-mode:vertical-rl]">{label}</span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, r) => (
              <tr key={labels[r]}>
                <th scope="row" className="pr-2 text-right font-normal whitespace-nowrap">{labels[r]}</th>
                {row.map((count, c) => {
                  const value = share(r, c);
                  return (
                    <td
                      key={c}
                      tabIndex={count ? 0 : -1}
                      onPointerEnter={() => setCell([r, c])}
                      onFocus={() => setCell([r, c])}
                      aria-label={`${labels[r]} read as ${labels[c]}: ${count}`}
                      className="h-8 rounded text-center tabular-nums"
                      style={{
                        background: `color-mix(in oklab, var(--sign) ${Math.round(value * 100)}%, var(--panel))`,
                        color: value > 0.55 ? "#fff" : "var(--ink)",
                      }}
                    >
                      {count || ""}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
