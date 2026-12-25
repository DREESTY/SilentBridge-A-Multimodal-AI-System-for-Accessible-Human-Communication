"use client";

import { Moon, Sun } from "lucide-react";
import { ThemeProvider as Provider, useTheme } from "next-themes";
import type { ReactNode } from "react";
import { Toaster } from "sonner";
import { Button } from "@/components/ui/button";

export const ThemeProvider = ({ children }: { children: ReactNode }) => (
  <Provider attribute="class" defaultTheme="system" enableSystem disableTransitionOnChange>
    {children}
    <Toaster position="bottom-center" theme="system" richColors closeButton />
  </Provider>
);

export function ThemeToggle({ className }: { className?: string }) {
  const { resolvedTheme, setTheme } = useTheme();
  return (
    <Button
      variant="ghost"
      size="icon"
      className={className}
      aria-label="Switch between light and dark"
      onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}
    >
      <Sun aria-hidden className="hidden dark:block" />
      <Moon aria-hidden className="dark:hidden" />
    </Button>
  );
}
