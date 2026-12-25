import Link from "next/link";

/** Two hands of a bridge: an arch over a deck, each half in its own colour. */
export const Logo = ({ className = "" }: { className?: string }) => (
  <Link href="/" className={`inline-flex min-h-11 items-center gap-2.5 text-xl font-bold ${className}`}>
    <svg viewBox="0 0 40 28" aria-hidden className="h-7 w-10" fill="none" strokeWidth="4.5" strokeLinecap="round">
      <path d="M3 24C3 12 10 4 20 4" stroke="var(--sign)" />
      <path d="M37 24C37 12 30 4 20 4" stroke="var(--lip)" />
      <path d="M12 24v-8M20 24V13M28 24v-8" stroke="currentColor" strokeWidth="3" />
    </svg>
    SilentBridge
  </Link>
);
