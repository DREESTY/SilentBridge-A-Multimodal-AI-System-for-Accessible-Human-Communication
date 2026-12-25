"use client";

import * as Radix from "@radix-ui/react-tabs";
import type { ComponentProps } from "react";
import { cn } from "@/lib/utils";

export const Tabs = Radix.Root;
export const TabsContent = Radix.Content;

export const TabsList = ({ className, ...props }: ComponentProps<typeof Radix.List>) => (
  <Radix.List className={cn("inline-flex max-w-full gap-1 overflow-x-auto rounded-xl bg-panel p-1", className)} {...props} />
);

export const TabsTrigger = ({ className, ...props }: ComponentProps<typeof Radix.Trigger>) => (
  <Radix.Trigger
    className={cn(
      "inline-flex min-h-11 items-center gap-2 rounded-lg px-4 font-semibold whitespace-nowrap text-muted transition-colors hover:text-ink data-[state=active]:bg-bg data-[state=active]:text-ink data-[state=active]:shadow-sm [&_svg]:size-5",
      className,
    )}
    {...props}
  />
);
