import type { Metadata } from "next";
import { PageHeader } from "@/components/app-shell";
import { Conversation } from "@/components/conversation";

export const metadata: Metadata = { title: "Conversation" };

export default function Page() {
  return (
    <>
      <PageHeader title="Conversation">
        Hearing and Deaf people, one screen. Speak and it is written down large, or type and it is spoken.
      </PageHeader>
      <Conversation />
    </>
  );
}
