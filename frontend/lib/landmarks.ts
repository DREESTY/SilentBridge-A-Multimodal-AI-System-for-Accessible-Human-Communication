/** MediaPipe results to the flat 75-point layout the API expects, plus drawing data. */

export const POINTS = 75;
export const FLAT = POINTS * 2;
export const MIN_HAND_FRAMES = 5;
export const LEFT_HAND = 33;
export const RIGHT_HAND = 54;

export type Point = [x: number, y: number];

const LEFT_WRIST = 15;
const RIGHT_WRIST = 16;
const REACH = 0.6; // how far, in shoulder widths, a hand may be from its wrist

const clamp = (v: number) => Math.min(9.999, Math.max(-9.999, Math.round(v * 1e4) / 1e4));

/**
 * Merge body and hand detections into one frame. A hand is accepted only where
 * the body model sees a wrist, which also decides left from right and drops
 * duplicates. Undetected parts stay zero, as in the training data.
 */
export function toFrame(body: Point[] | undefined, hands: Point[][], aspect: number): number[] {
  const out = new Array<number>(FLAT).fill(0);
  if (!body || body.length < 33) return out;
  const write = (points: Point[], start: number, count: number) => {
    for (let i = 0; i < count; i++) {
      out[(start + i) * 2] = clamp(points[i]![0]);
      out[(start + i) * 2 + 1] = clamp(points[i]![1]);
    }
  };
  write(body, 0, 33);
  const gap = (a: Point, b: Point) => Math.hypot((a[0] - b[0]) * aspect, a[1] - b[1]);
  const limit = REACH * gap(body[11]!, body[12]!);
  const pairs = hands
    .flatMap((hand) =>
      [
        [LEFT_WRIST, LEFT_HAND],
        [RIGHT_WRIST, RIGHT_HAND],
      ].map(([wrist, start]) => ({ hand, start: start!, distance: gap(hand[0]!, body[wrist!]!) })),
    )
    .filter((pair) => pair.distance <= limit)
    .sort((a, b) => a.distance - b.distance);
  const used = new Set<unknown>();
  for (const { hand, start } of pairs) {
    if (used.has(hand) || used.has(start)) continue;
    used.add(hand).add(start);
    write(hand, start, 21);
  }
  return out;
}

export const hasHands = (frame: number[]) => frame.slice(LEFT_HAND * 2).some((v) => v !== 0);
export const hasBody = (frame: number[]) => frame[22] !== 0 || frame[23] !== 0;

export const HAND_BONES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11],
  [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];

export const BODY_BONES: [number, number][] = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
];

/** Drop resting frames before and after a sign so practice compares like with like. */
export function signedPart(captured: { frame: number[]; time: number }[], pad = 0.12) {
  const seen = captured.filter((c) => hasHands(c.frame));
  if (seen.length < MIN_HAND_FRAMES) return null;
  const from = seen[0]!.time - pad;
  const to = seen.at(-1)!.time + pad;
  const kept = captured.filter((c) => c.time >= from && c.time <= to);
  return { frames: kept.map((c) => c.frame), duration_seconds: Math.max(0.1, kept.at(-1)!.time - kept[0]!.time) };
}
