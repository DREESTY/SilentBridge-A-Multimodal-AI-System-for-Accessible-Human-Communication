import type { Metadata } from "next";
import { PageHeader } from "@/components/app-shell";
import { MultimodalStudio } from "@/components/multimodal-studio";

export const metadata: Metadata = { title: "Combined input" };

export default function Page() {
  return (
    <>
      <PageHeader title="Combined input">
        Give one word in two or three ways. SilentBridge weighs each input by how sure it is.
      </PageHeader>
      <MultimodalStudio />
    </>
  );
}
