import type { Metadata } from "next";
import { PageHeader } from "@/components/app-shell";
import { Insights } from "@/components/insights";

export const metadata: Metadata = { title: "Model insights" };

export default function Page() {
  return (
    <>
      <PageHeader title="Model insights">
        Measured on held-out data. If a model hasn’t been trained, nothing is shown for it.
      </PageHeader>
      <Insights />
    </>
  );
}
