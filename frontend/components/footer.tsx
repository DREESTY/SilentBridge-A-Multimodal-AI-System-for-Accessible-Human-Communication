import Link from "next/link";
import { Logo } from "@/components/logo";
import { REPOSITORY } from "@/lib/site";

export const Footer = () => (
  <footer className="border-t">
    <div className="mx-auto grid max-w-6xl gap-8 px-5 py-10 md:grid-cols-[2fr_1fr_1fr]">
      <div>
        <Logo />
        <p className="mt-3 max-w-md text-muted">
          Predictions assist communication and can be wrong. Don&apos;t rely on SilentBridge for medical, legal or
          emergency communication.
        </p>
      </div>
      <nav aria-label="Product" className="grid content-start gap-1">
        <Link className="py-1.5 hover:underline" href="/translate">Sign translator</Link>
        <Link className="py-1.5 hover:underline" href="/lip-reading">Lip reading</Link>
        <Link className="py-1.5 hover:underline" href="/multimodal">Combined input</Link>
        <Link className="py-1.5 hover:underline" href="/learn">Learn ISL</Link>
      </nav>
      <nav aria-label="Project" className="grid content-start gap-1">
        <Link className="py-1.5 hover:underline" href="/insights">Model insights</Link>
        <Link className="py-1.5 hover:underline" href="/about">How it works</Link>
        <Link className="py-1.5 hover:underline" href="/about#privacy">Privacy</Link>
        <a className="py-1.5 hover:underline" href={REPOSITORY}>Source code</a>
      </nav>
    </div>
  </footer>
);
