"use client";

import { Menu, X } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState, type ReactNode } from "react";
import { Logo } from "@/components/logo";
import { ThemeToggle } from "@/components/theme";
import { Button } from "@/components/ui/button";
import { NAV } from "@/lib/site";
import { cn } from "@/lib/utils";

export function AppShell({ children }: { children: ReactNode }) {
  const path = usePathname();
  const [open, setOpen] = useState(false);

  const links = NAV.map(({ href, label, icon: Icon }) => {
    const here = path === href;
    return (
      <Link
        key={href}
        href={href}
        aria-current={here ? "page" : undefined}
        onClick={() => setOpen(false)}
        className={cn(
          "flex min-h-11 items-center gap-3 rounded-xl px-3 font-medium",
          here ? "bg-brand text-on-brand" : "text-ink hover:bg-line/50",
        )}
      >
        <Icon aria-hidden className="size-5 shrink-0" />
        {label}
      </Link>
    );
  });

  return (
    <div className="min-h-dvh lg:grid lg:grid-cols-[15.5rem_minmax(0,1fr)]">
      <aside className="sticky top-0 hidden h-dvh flex-col gap-6 bg-panel p-4 lg:flex">
        <Logo className="px-2" />
        <nav aria-label="Main" className="grid gap-1">{links}</nav>
        <ThemeToggle className="mt-auto" />
      </aside>
      <header className="sticky top-0 z-40 border-b bg-bg lg:hidden">
        <div className="flex items-center justify-between px-4 py-2">
          <Logo />
          <div className="flex">
            <ThemeToggle />
            <Button
              variant="ghost"
              size="icon"
              aria-expanded={open}
              aria-controls="mobile-nav"
              aria-label={open ? "Close menu" : "Open menu"}
              onClick={() => setOpen((o) => !o)}
            >
              {open ? <X aria-hidden /> : <Menu aria-hidden />}
            </Button>
          </div>
        </div>
        {open && (
          <nav id="mobile-nav" aria-label="Main" className="grid gap-1 border-t p-3">{links}</nav>
        )}
      </header>
      <main id="main" className="mx-auto w-full max-w-6xl min-w-0 px-4 py-6 sm:px-8 sm:py-10">{children}</main>
    </div>
  );
}

export const PageHeader = ({ title, children }: { title: string; children: ReactNode }) => (
  <div className="mb-7 max-w-3xl">
    <h1 className="text-3xl font-bold sm:text-4xl">{title}</h1>
    <p className="mt-2.5 text-lg text-muted">{children}</p>
  </div>
);
