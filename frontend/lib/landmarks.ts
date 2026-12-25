/** MediaPipe results to the flat 75-point layout the API expects, plus drawing data. */

export const POINTS = 75;
export const FLAT = POINTS * 2;
export const LEFT_HAND = 33;
export const RIGHT_HAND = 54;

export interface Point {
  x: number;
  y: number;
}

export interface HolisticLike {
  poseLandmarks?: Point[][];
  leftHandLandmarks?: Point[][];
  rightHandLandmarks?: Point[][];
}

const clamp = (v: number) => Math.min(9.999, Math.max(-9.999, Math.round(v * 1e4) / 1e4));

/** Undetected parts stay zero, which is how the models were trained to see them. */
export function toFrame(result: HolisticLike): number[] {
  const out = new Array<number>(FLAT).fill(0);
  const write = (points: Point[] | undefined, start: number, count: number) => {
    if (!points || points.length < count) return;
    for (let i = 0; i < count; i++) {
      out[(start + i) * 2] = clamp(points[i]!.x);
      out[(start + i) * 2 + 1] = clamp(points[i]!.y);
    }
  };
  write(result.poseLandmarks?.[0], 0, 33);
  write(result.leftHandLandmarks?.[0], LEFT_HAND, 21);
  write(result.rightHandLandmarks?.[0], RIGHT_HAND, 21);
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
export function trimToHands(frames: number[][], pad = 3): number[][] {
  const first = frames.findIndex(hasHands);
  if (first < 0) return [];
  let last = frames.length - 1;
  while (last > first && !hasHands(frames[last]!)) last--;
  return frames.slice(Math.max(0, first - pad), last + pad + 1);
}
