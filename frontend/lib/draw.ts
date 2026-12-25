import { BODY_BONES, HAND_BONES, LEFT_HAND, RIGHT_HAND } from "@/lib/landmarks";

export interface Palette {
  body: string;
  left: string;
  right: string;
  joint: string;
}

/** Draw one 75-point frame. `map` turns landmark coordinates into canvas pixels. */
export function drawFigure(
  context: CanvasRenderingContext2D,
  frame: number[],
  map: (x: number, y: number) => [number, number],
  palette: Palette,
  scale: number,
  head = false,
) {
  const at = (i: number): [number, number] | null => {
    const x = frame[i * 2]!;
    const y = frame[i * 2 + 1]!;
    return x === 0 && y === 0 ? null : map(x, y);
  };
  const bones = (list: [number, number][], offset: number, color: string, width: number) => {
    context.strokeStyle = color;
    context.lineWidth = width;
    context.beginPath();
    for (const [a, b] of list) {
      const from = at(a + offset);
      const to = at(b + offset);
      if (!from || !to) continue;
      context.moveTo(...from);
      context.lineTo(...to);
    }
    context.stroke();
  };
  context.lineCap = "round";
  context.lineJoin = "round";
  bones(BODY_BONES, 0, palette.body, scale * 0.09);
  if (head) {
    const nose = at(0);
    const left = at(7);
    const right = at(8);
    const shoulders = [at(11), at(12)];
    if (nose && left && right && shoulders[0] && shoulders[1]) {
      const radius = Math.abs(left[0] - right[0]) * 0.68;
      context.beginPath();
      context.ellipse(nose[0], nose[1] - radius * 0.15, radius, radius * 1.28, 0, 0, Math.PI * 2);
      context.moveTo(nose[0], nose[1] + radius * 1.13);
      context.lineTo((shoulders[0][0] + shoulders[1][0]) / 2, (shoulders[0][1] + shoulders[1][1]) / 2);
      context.stroke();
    }
  }
  for (const [offset, color] of [
    [LEFT_HAND, palette.left],
    [RIGHT_HAND, palette.right],
  ] as const) {
    bones(HAND_BONES, offset, color, scale * 0.032);
    context.fillStyle = palette.joint;
    for (let i = 0; i < 21; i++) {
      const point = at(offset + i);
      if (!point) continue;
      context.beginPath();
      context.arc(point[0], point[1], scale * 0.022, 0, Math.PI * 2);
      context.fill();
    }
  }
}
