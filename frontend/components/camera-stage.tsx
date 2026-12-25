"use client";

import { Camera, CameraOff, Loader2 } from "lucide-react";
import type { ReactNode, RefObject } from "react";
import { Button } from "@/components/ui/button";
import type { CameraProblem, CameraState } from "@/hooks/use-camera";
import { cn } from "@/lib/utils";

/** The mirrored webcam view with every camera state, shared by all camera pages. */
export function CameraStage({
  videoRef,
  state,
  problem,
  onStart,
  prompt,
  startLabel = "Start camera",
  live,
  children,
  className,
}: {
  videoRef: RefObject<HTMLVideoElement | null>;
  state: CameraState;
  problem: CameraProblem | null;
  onStart: () => void;
  prompt: string;
  startLabel?: string;
  live?: ReactNode;
  children?: ReactNode;
  className?: string;
}) {
  return (
    <div className={cn("relative aspect-video overflow-hidden rounded-2xl bg-[#062a32] text-white max-sm:aspect-[4/5]", className)}>
      <video
        ref={videoRef}
        muted
        playsInline
        aria-label="Your camera"
        className={cn("size-full -scale-x-100 object-cover", state !== "on" && "invisible")}
      />
      {children}
      {state === "on" && (
        <p className="absolute top-3 left-3 flex items-center gap-2 rounded-full bg-black/65 px-3 py-1.5 text-sm font-semibold">
          <span aria-hidden className="size-2.5 animate-pulse rounded-full bg-[#ff5b4a]" />
          {live ?? "Camera on"}
        </p>
      )}
      {state !== "on" && (
        <div className="absolute inset-0 grid place-items-center overflow-y-auto p-5">
          <div role={state === "error" ? "alert" : undefined} className="flex max-w-sm flex-col items-center gap-3 text-center">
            {state === "error" ? <CameraOff aria-hidden className="size-9" /> : <Camera aria-hidden className="size-9" />}
            {state === "error" && problem ? (
              <>
                <p className="text-xl font-bold">{problem.title}</p>
                <p className="text-white/85">{problem.help}</p>
              </>
            ) : (
              <p className="text-lg text-white/90">{state === "requesting" ? "Allow camera access in your browser to continue." : prompt}</p>
            )}
            <Button variant="inverse" onClick={onStart} disabled={state === "requesting"} className="mt-1">
              {state === "requesting" && <Loader2 aria-hidden className="animate-spin" />}
              {state === "error" ? "Try again" : state === "requesting" ? "Waiting for permission" : startLabel}
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
