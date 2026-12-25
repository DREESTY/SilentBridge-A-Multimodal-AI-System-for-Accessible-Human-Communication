import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";
import type { ComponentProps } from "react";
import { cn } from "@/lib/utils";

const button = cva(
  "inline-flex min-h-11 items-center justify-center gap-2 rounded-xl px-5 text-base font-semibold whitespace-nowrap transition-colors disabled:opacity-50 [&_svg]:size-5 [&_svg]:shrink-0",
  {
    variants: {
      variant: {
        primary: "bg-brand text-on-brand hover:bg-brand/88",
        outline: "border border-line bg-bg text-ink hover:bg-panel",
        ghost: "text-ink hover:bg-panel",
        danger: "bg-bad text-bg hover:bg-bad/88",
        inverse: "bg-white text-[#062a32] hover:bg-white/88",
      },
      size: { default: "", icon: "w-11 px-0", large: "min-h-13 px-7 text-lg" },
    },
    defaultVariants: { variant: "primary", size: "default" },
  },
);

export function Button({
  className,
  variant,
  size,
  asChild,
  type,
  ...props
}: ComponentProps<"button"> & VariantProps<typeof button> & { asChild?: boolean }) {
  const Component = asChild ? Slot : "button";
  return (
    <Component {...(!asChild && { type: type ?? "button" })} className={cn(button({ variant, size }), className)} {...props} />
  );
}
