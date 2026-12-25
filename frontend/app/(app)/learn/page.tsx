import type { Metadata } from "next";
import { PageHeader } from "@/components/app-shell";
import { Learn } from "@/components/learn";

export const metadata: Metadata = { title: "Learn ISL" };

export default function Page() {
  return (
    <>
      <PageHeader title="Learn ISL">
        Watch real recorded signs, then practise them and see what to adjust.
      </PageHeader>
      <Learn />
    </>
  );
}
