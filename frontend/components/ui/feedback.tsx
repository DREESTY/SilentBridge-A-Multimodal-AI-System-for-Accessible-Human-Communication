import { AlertTriangle, CheckCircle2, Info, RotateCw, XCircle, type LucideIcon } from "lucide-react";
import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

type Tone = "good" | "warn" | "bad" | "info";
const TONES: Record<Tone, { icon: LucideIcon; color: string }> = {
  good: { icon: CheckCircle2, color: "text-good" },
  warn: { icon: AlertTriangle, color: "text-warn" },
  bad: { icon: XCircle, color: "text-bad" },
  info: { icon: Info, color: "text-brand" },
};

export function Notice({
  tone = "info",
  title,
  children,
  action,
  className,
}: {
  tone?: Tone;
  title?: string;
  children?: ReactNode;
  action?: ReactNode;
  className?: string;
}) {
  const { icon: Icon, color } = TONES[tone];
  return (
    <div role={tone === "bad" ? "alert" : "status"} className={cn("flex gap-3 rounded-xl bg-panel p-4", className)}>
      <Icon aria-hidden className={cn("mt-0.5 size-5 shrink-0", color)} />
      <div className="min-w-0 flex-1">
        {title && <p className="font-semibold">{title}</p>}
        {children && <div className="text-muted">{children}</div>}
        {action && <div className="mt-3">{action}</div>}
      </div>
    </div>
  );
}

export const LoadError = ({ error, retry }: { error: Error; retry: () => void }) => (
  <Notice
    tone="bad"
    title="This didn't load"
    action={
      <Button variant="outline" onClick={retry}>
        <RotateCw aria-hidden /> Try again
      </Button>
    }
  >
    {error.message}
  </Notice>
);

export function Empty({ icon: Icon, title, children }: { icon: LucideIcon; title: string; children?: ReactNode }) {
  return (
    <div className="flex flex-col items-center gap-2 px-4 py-8 text-center">
      <Icon aria-hidden className="size-8 text-muted" />
      <p className="font-semibold">{title}</p>
      {children && <div className="max-w-md text-muted">{children}</div>}
    </div>
  );
}

export const Skeleton = ({ className }: { className?: string }) => (
  <div aria-hidden className={cn("animate-pulse rounded-xl bg-panel", className)} />
);

export const Loading = ({ label = "Loading", className }: { label?: string; className?: string }) => (
  <div role="status" className={cn("grid gap-3", className)}>
    <span className="sr-only">{label}</span>
    <Skeleton className="h-6 w-2/3" />
    <Skeleton className="h-24" />
  </div>
);

export function Meter({
  label,
  value,
  color = "var(--brand)",
  threshold,
}: {
  label: string;
  value: number;
  color?: string;
  threshold?: number;
}) {
  const shown = Math.round(Math.min(1, Math.max(0, value)) * 100);
  return (
    <div>
      <div className="flex justify-between gap-3">
        <span className="min-w-0 truncate">{label}</span>
        <span className="tabular-nums text-muted">{shown}%</span>
      </div>
      <div
        role="meter"
        aria-label={label}
        aria-valuenow={shown}
        aria-valuemin={0}
        aria-valuemax={100}
        className="relative mt-1 h-2 rounded-full bg-line/70"
      >
        <div
          className="h-full rounded-full transition-[width] duration-200"
          style={{ width: `${shown}%`, background: color }}
        />
        {threshold != null && (
          <span
            title={`Needed to accept: ${Math.round(threshold * 100)}%`}
            className="absolute -top-1 h-4 w-0.5 bg-ink"
            style={{ left: `${threshold * 100}%` }}
          />
        )}
      </div>
    </div>
  );
}

export const Badge = ({ children, className }: { children: ReactNode; className?: string }) => (
  <span className={cn("inline-flex items-center gap-1.5 rounded-full bg-panel px-3 py-1 text-sm font-semibold", className)}>
    {children}
  </span>
);
