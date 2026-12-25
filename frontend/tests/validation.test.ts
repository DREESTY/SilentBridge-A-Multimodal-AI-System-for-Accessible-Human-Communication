import { describe, expect, it } from "vitest";
import { hasHands, trimToHands } from "@/lib/landmarks";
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
    const kept = trimToHands(clip);
    expect(kept.filter(hasHands)).toHaveLength(10);
    expect(kept.length).toBeLessThan(25);
    expect(trimToHands(Array.from({ length: 12 }, still)).filter(hasHands)).toHaveLength(0);
  });
});
