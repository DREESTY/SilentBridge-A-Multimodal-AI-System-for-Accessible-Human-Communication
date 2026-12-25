"use client";

import { AnimatePresence, motion } from "motion/react";
import { useEffect, useState } from "react";
import { SignFigure } from "@/components/sign-figure";
import signs from "@/lib/hero-signs.json";

const SPEED = 0.7;

export function HeroSigner() {
  const [index, setIndex] = useState(0);
  const sign = signs[index]!;

  useEffect(() => {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const timer = setTimeout(
      () => setIndex((i) => (i + 1) % signs.length),
      ((sign.seconds * 1.35 * 2) / SPEED) * 1000,
    );
    return () => clearTimeout(timer);
  }, [index, sign.seconds]);

  return (
    <div className="relative h-[21rem] sm:h-[30rem]">
      <SignFigure
        key={index}
        frames={sign.frames}
        seconds={sign.seconds}
        speed={SPEED}
        label={sign.label}
        controls={false}
        className="size-full rounded-none bg-transparent dark:bg-transparent"
      />
      <div className="absolute inset-x-0 bottom-3 flex justify-center">
        <AnimatePresence mode="wait">
          <motion.p
            key={sign.label}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -10 }}
            className="rounded-2xl bg-white px-7 py-3 text-3xl font-bold text-[#062a32]"
          >
            {sign.label}
          </motion.p>
        </AnimatePresence>
      </div>
    </div>
  );
}
