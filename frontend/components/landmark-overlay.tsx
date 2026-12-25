"use client";

import { useImperativeHandle, useRef, type Ref } from "react";
import { drawFigure } from "@/lib/draw";

export interface OverlayHandle {
  draw(frame: number[], aspect: number): void;
  clear(): void;
}

/** Canvas above the mirrored, cover-fitted video. Drawn imperatively at frame rate. */
export function LandmarkOverlay({ ref }: { ref: Ref<OverlayHandle> }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  useImperativeHandle(ref, () => ({
    draw(frame, aspect) {
      const canvas = canvasRef.current;
      const context = canvas?.getContext("2d");
      if (!canvas || !context) return;
      const { clientWidth: width, clientHeight: height } = canvas;
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      context.clearRect(0, 0, width, height);
      // Same geometry as object-fit: cover, then mirrored like the video.
      const shownHeight = Math.max(height, width / aspect);
      const shownWidth = shownHeight * aspect;
      const map = (x: number, y: number): [number, number] => [
        width - ((x - 0.5) * shownWidth + width / 2),
        (y - 0.5) * shownHeight + height / 2,
      ];
      const [leftX] = map(frame[22]!, frame[23]!);
      const [rightX] = map(frame[24]!, frame[25]!);
      const unit = Math.max(60, Math.abs(leftX - rightX));
      context.globalAlpha = 0.92;
      drawFigure(context, frame, map, { body: "rgba(255,255,255,.45)", left: "#ff8a68", right: "#7be0da", joint: "#fff" }, unit * 0.7);
    },
    clear() {
      const canvas = canvasRef.current;
      canvas?.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
    },
  }));
  return <canvas ref={canvasRef} aria-hidden className="pointer-events-none absolute inset-0 size-full" />;
}
