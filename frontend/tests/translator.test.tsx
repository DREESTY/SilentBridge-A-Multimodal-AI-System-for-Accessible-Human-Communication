import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Translator } from "@/components/translator";
import { json, mockApi } from "./helpers";

type OnFrame = (frame: number[], seconds: number, aspect: number) => void;
let onFrame: OnFrame = () => {};

vi.mock("@/hooks/use-camera", () => ({
  useCamera: () => ({ videoRef: { current: null }, state: "on", problem: null, start: vi.fn(), stop: vi.fn() }),
}));
vi.mock("@/hooks/use-landmarks", () => ({
  useLandmarks: (_video: unknown, _active: boolean, handler: OnFrame) => {
    onFrame = handler;
    return { state: "running", fps: 20, retry: vi.fn() };
  },
}));

const sign = (id: string, label: string, confidence: number) => ({ id, label, category: "Greetings", confidence });
const update = (state: string, live: object[] = [], committed: object | null = null) => ({
  state, message: `State: ${state}`, live, committed, threshold: 0.8, model: "sign-test",
});

/** Answer each batch of frames with the next update, then keep waiting. */
async function play(updates: object[]) {
  const calls = mockApi({
    "GET /models/status": () => json({ models: [] }),
    "GET /history": () => json({ items: [], total: 0 }),
    "POST /history": () => json({ id: "1" }, 201),
    "POST /sign/stream": () => json(updates.shift() ?? update("waiting")),
  });
  render(<Translator />);
  const timer = setInterval(() => onFrame(new Array(150).fill(0.5), performance.now() / 1000, 16 / 9), 20);
  await waitFor(() => expect(updates).toHaveLength(0), { timeout: 4000 });
  await act(async () => void (await new Promise((r) => setTimeout(r, 500)))); // further "waiting" updates arrive
  clearInterval(timer);
  return calls;
}
const message = () => screen.getByLabelText<HTMLTextAreaElement>(/Recognised text/);

describe("sign translator", () => {
  beforeEach(() => vi.stubGlobal("crypto", { ...crypto, randomUUID: () => "0".repeat(32) }));

  it("adds recognised signs to an editable message and can remove them", async () => {
    const hello = sign("hello", "Hello", 0.95);
    const thanks = sign("thank-you", "Thank you", 0.9);
    await play([update("recognised", [hello], hello), update("recognised", [thanks], thanks)]);
    expect(message()).toHaveValue("Hello thank you");
    const user = userEvent.setup();
    await user.type(message(), "!");
    expect(message()).toHaveValue("Hello thank you!");
    await user.click(screen.getByRole("button", { name: "Clear message" }));
    expect(message()).toHaveValue("");
  });

  it("never adds an uncertain sign by itself, but offers the candidates", async () => {
    await play([update("uncertain", [sign("red", "Red", 0.5), sign("blue", "Blue", 0.3)])]);
    expect(message()).toHaveValue("");
    await userEvent.click(screen.getByRole("button", { name: "Blue" }));
    expect(message()).toHaveValue("Blue");
    expect(screen.queryByRole("group", { name: "Suggestions" })).not.toBeInTheDocument();
  });
});
