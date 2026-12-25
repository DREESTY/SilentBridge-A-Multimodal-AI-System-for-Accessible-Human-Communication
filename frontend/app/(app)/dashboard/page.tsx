import type { Metadata } from "next";
import { PageHeader } from "@/components/app-shell";
import { Dashboard } from "@/components/dashboard";

export const metadata: Metadata = { title: "Dashboard" };

export default function Page() {
  return (
    <>
      <PageHeader title="What would you like to do?">Choose a way to communicate, or pick up where you left off.</PageHeader>
      <Dashboard />
    </>
  );
}
