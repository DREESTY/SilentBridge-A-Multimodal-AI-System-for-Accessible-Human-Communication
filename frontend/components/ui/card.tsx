import type { ComponentProps, ReactNode } from "react";
import { cn } from "@/lib/utils";

export const Card = ({ className, ...props }: ComponentProps<"section">) => (
  <section className={cn("min-w-0 rounded-2xl border border-line bg-bg p-5 sm:p-6", className)} {...props} />
);

export const CardTitle = ({ children, aside }: { children: ReactNode; aside?: ReactNode }) => (
  <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
    <h2 className="text-xl font-bold">{children}</h2>
    {aside}
  </div>
);
