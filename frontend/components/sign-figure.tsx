"use client";

import { Pause, Play } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { drawFigure } from "@/lib/draw";
import { cn } from "@/lib/utils";

/**
 * Plays a recorded sign as a moving figure. Frames are in shoulder widths from
 * the shoulder midpoint, as served by the reference endpoint.
 */
export function SignFigure({
  frames,
  seconds,
  label,
  className,
  controls = true,
  speed = 1,
}: {
  frames: number[][];
  seconds: number;
  label: string;
  className?: string;
  controls?: boolean;
  speed?: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [playing, setPlaying] = useState(true);
  const progress = useRef(0.45);

  useEffect(() => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context || frames.length === 0) return;
    // Frame the whole performance: head to waist at least, wider if the hands travel further.
    let top = -2.05;
    let side = 1.25;
    for (const frame of frames)
      for (let i = 66; i < frame.length; i += 2) {
        top = Math.min(top, frame[i + 1]! - 0.15);
        side = Math.max(side, Math.abs(frame[i]!) + 0.15);
      }
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    let request = 0;
    let previous = performance.now();

    const paint = () => {
      const { clientWidth: width, clientHeight: height } = canvas;
      const ratio = Math.min(devicePixelRatio, 2);
      if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
        canvas.width = Math.round(width * ratio);
        canvas.height = Math.round(height * ratio);
      }
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      context.clearRect(0, 0, width, height);
      const unit = Math.min(width / (2 * side), height / (1.6 - top));
      const at = Math.min(1, progress.current) * (frames.length - 1);
      const frame = frames[Math.round(at)]!;
      drawFigure(
        context,
        frame,
        (x, y) => [width / 2 + x * unit, (y - top) * unit],
        { body: "#5d8d95", left: "#ff8a68", right: "#7be0da", joint: "#ffffff" },
        unit,
        true,
      );
    };
    const loop = (now: number) => {
      // Hold the last pose briefly so the loop reads as separate repetitions.
      progress.current += ((now - previous) / 1000 / Math.max(seconds, 0.5)) * speed;
      previous = now;
      if (progress.current > 1.35) progress.current = 0;
      paint();
      request = requestAnimationFrame(loop);
    };
    const observer = new ResizeObserver(paint);
    observer.observe(canvas);
    if (playing && !still) request = requestAnimationFrame(loop);
    else paint();
    return () => {
      cancelAnimationFrame(request);
      observer.disconnect();
    };
  }, [frames, seconds, playing, speed]);

  return (
    <div className={cn("relative overflow-hidden rounded-2xl bg-deep dark:bg-[#0a3039]", className)}>
      <canvas ref={canvasRef} role="img" aria-label={`Moving figure showing the sign for ${label}`} className="block size-full" />
      {controls && (
        <button
          type="button"
          onClick={() => setPlaying((p) => !p)}
          aria-label={playing ? "Pause the sign" : "Play the sign"}
          className="absolute right-3 bottom-3 grid size-11 place-items-center rounded-full bg-white/15 text-white hover:bg-white/25"
        >
          {playing ? <Pause aria-hidden className="size-5" /> : <Play aria-hidden className="size-5" />}
        </button>
      )}
    </div>
  );
}
