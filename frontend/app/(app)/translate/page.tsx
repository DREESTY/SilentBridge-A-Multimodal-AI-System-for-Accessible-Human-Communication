import type { Metadata } from "next";
import { PageHeader } from "@/components/app-shell";
import { Translator } from "@/components/translator";

export const metadata: Metadata = { title: "Sign translator" };

export default function Page() {
  return (
    <>
      <PageHeader title="Sign translator">
        Sign one word at a time, then lower your hands. Recognised signs are added to your message.
      </PageHeader>
      <Translator />
    </>
  );
}
