import type { Metadata } from "next";
import { PageHeader } from "@/components/app-shell";
import { LipStudio } from "@/components/lip-studio";

export const metadata: Metadata = { title: "Lip reading" };

export default function Page() {
  return (
    <>
      <PageHeader title="Lip reading">
        Upload or record a short video of someone speaking. Only lip movement is used; sound is never recorded or read.
      </PageHeader>
      <LipStudio />
    </>
  );
}
