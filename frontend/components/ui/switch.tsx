"use client";

import * as Radix from "@radix-ui/react-switch";

export const Switch = ({
  id,
  label,
  checked,
  onChange,
}: {
  id: string;
  label: string;
  checked: boolean;
  onChange: (value: boolean) => void;
}) => (
  <label htmlFor={id} className="flex min-h-11 cursor-pointer items-center gap-3">
    <Radix.Root
      id={id}
      checked={checked}
      onCheckedChange={onChange}
      className="h-7 w-12 shrink-0 rounded-full bg-muted/50 p-0.5 transition-colors data-[state=checked]:bg-brand"
    >
      <Radix.Thumb className="block size-6 rounded-full bg-white shadow transition-transform data-[state=checked]:translate-x-5" />
    </Radix.Root>
    {label}
  </label>
);
