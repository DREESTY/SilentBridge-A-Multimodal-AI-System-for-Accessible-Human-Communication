"use client";

import { Button } from "@/components/ui/button";
import { Notice } from "@/components/ui/feedback";

export default function ErrorPage({ reset }: { error: Error; reset: () => void }) {
  return (
    <Notice tone="bad" title="This page ran into a problem" action={<Button onClick={reset}>Try again</Button>}>
      Nothing you saved was lost.
    </Notice>
  );
}
