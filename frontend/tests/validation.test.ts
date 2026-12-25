import { describe, expect, it } from "vitest";
import { FLAT, hasHands, LEFT_HAND, RIGHT_HAND, toFrame, signedPart, type Point } from "@/lib/landmarks";
import { MAX_UPLOAD_MB, videoProblem } from "@/lib/validation";

describe("video validation", () => {
  it.each(["a.mp4", "b.WEBM", "c.mov", "d.mpg"])("accepts %s", (name) => {
    expect(videoProblem({ name, size: 1000 })).toBeNull();
  });
  it.each(["song.mp3", "photo.jpg", "clip.mp4.exe", "noextension"])("rejects %s", (name) => {
    expect(videoProblem({ name, size: 1000 })).toMatch(/isn't supported/);
  });
  it("rejects empty and oversized files", () => {
    expect(videoProblem({ name: "a.mp4", size: 0 })).toMatch(/empty/);
    expect(videoProblem({ name: "a.mp4", size: MAX_UPLOAD_MB * 1024 * 1024 + 1 })).toMatch(/over 40 MB/);
  });
});

describe("landmark trimming", () => {
  const still = () => new Array<number>(150).fill(0);
  const signing = () => still().map((_, i) => (i >= 66 && i < 108 ? 0.5 : 0));

  it("knows when hands are visible", () => {
    expect(hasHands(still())).toBe(false);
    expect(hasHands(signing())).toBe(true);
  });
  it("drops idle frames around a sign and handles no hands at all", () => {
    const clip = [...Array.from({ length: 30 }, still), ...Array.from({ length: 10 }, signing), ...Array.from({ length: 30 }, still)];
    const timed = (frames: number[][]) => frames.map((frame, i) => ({ frame, time: i / 25 }));
    const kept = signedPart(timed(clip))!;
    expect(kept.frames.filter(hasHands)).toHaveLength(10);
    expect(kept.frames.length).toBeLessThan(25);
    expect(kept.duration_seconds).toBeCloseTo((kept.frames.length - 1) / 25);
    expect(signedPart(timed(Array.from({ length: 12 }, still)))).toBeNull();
  });
});

describe("merging body and hands", () => {
  const body = Array.from({ length: 33 }, (): Point => [0.5, 0.5]);
  body[11] = [0.6, 0.4];
  body[12] = [0.4, 0.4];
  body[15] = [0.7, 0.6];
  body[16] = [0.3, 0.6];
  const hand = (x: number, y: number) => Array.from({ length: 21 }, (): Point => [x, y]);
  const at = (frame: number[], start: number) => frame.slice(start * 2, start * 2 + 2);

  it("assigns hands to the nearest wrist, whatever order they arrive in", () => {
    const frame = toFrame(body, [hand(0.31, 0.6), hand(0.69, 0.6)], 1);
    expect(frame).toHaveLength(FLAT);
    expect(at(frame, LEFT_HAND)).toEqual([0.69, 0.6]);
    expect(at(frame, RIGHT_HAND)).toEqual([0.31, 0.6]);
  });
  it("drops duplicates and hands far from any wrist", () => {
    const frame = toFrame(body, [hand(0.31, 0.6), hand(0.33, 0.6), hand(0.5, 0.95)], 1);
    expect(at(frame, RIGHT_HAND)).toEqual([0.31, 0.6]);
    expect(at(frame, LEFT_HAND)).toEqual([0, 0]);
  });
  it("reports nothing without a body", () => {
    expect(toFrame(undefined, [hand(0.3, 0.6)], 1).every((v) => v === 0)).toBe(true);
  });
});
