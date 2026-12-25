import Link from "next/link";
import { Button } from "@/components/ui/button";

export default function NotFound() {
  return (
    <main id="main" className="grid min-h-dvh place-items-center p-6 text-center">
      <div>
        <h1 className="text-4xl font-bold">This page doesn&apos;t exist</h1>
        <p className="mt-3 mb-6 text-lg text-muted">The link may be old or mistyped.</p>
        <Button asChild><Link href="/dashboard">Go to the dashboard</Link></Button>
      </div>
    </main>
  );
}
