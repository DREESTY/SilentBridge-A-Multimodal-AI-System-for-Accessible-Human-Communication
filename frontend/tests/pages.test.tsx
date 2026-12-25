import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { Dashboard } from "@/components/dashboard";
import { Insights } from "@/components/insights";
import { Learn } from "@/components/learn";
import { LipStudio } from "@/components/lip-studio";
import { json, mockApi } from "./helpers";

const status = (task: string, state: string, detail = "Details") => ({ task, label: `${task} model`, state, detail, model: null, version: null, kind: null });
const noHistory = { "GET /history": () => json({ items: [], total: 0 }) };

const LIP_RESULT = {
  text: "PLACE BLUE",
  confidence: 0.42,
  reliable: false,
  message: "This is a guess.",
  model: "lip-test",
  processing_ms: 1200,
  mouth_preview: [],
  quality: { duration_seconds: 3, frames: 75, face_visible: 1, warnings: ["The mouth is small."] },
};

async function addVideo(name = "clip.mp4") {
  const user = userEvent.setup({ applyAccept: false });
  await user.upload(screen.getByLabelText("Choose a video"), new File(["data"], name, { type: "video/mp4" }));
  return user;
}

describe("lip reading studio", () => {
  const models = { "GET /models/status": () => json({ models: [status("lip", "ready")] }) };

  it("refuses an unsupported file without contacting the server", async () => {
    const calls = mockApi({ ...models, ...noHistory });
    render(<LipStudio />);
    await addVideo("notes.pdf");
    expect(await screen.findByRole("alert")).toHaveTextContent("isn't supported");
    expect(calls.some((c) => c.path.startsWith("/lipreading"))).toBe(false);
  });

  it("shows processing, then a result labelled as a guess, and saves only on request", async () => {
    let answer!: (r: Response) => void;
    const calls = mockApi({
      ...models,
      ...noHistory,
      "POST /lipreading/predict": () => new Promise((resolve) => (answer = resolve)),
      "POST /history": () => json({ id: "1" }, 201),
    });
    render(<LipStudio />);
    const user = await addVideo();
    await user.click(screen.getByRole("button", { name: "Read lips" }));
    expect(screen.getByText(/Processing ·/)).toBeInTheDocument();
    answer(json(LIP_RESULT));
    expect(await screen.findByText("PLACE BLUE")).toBeInTheDocument();
    expect(screen.getByText("This is a guess.")).toBeInTheDocument();
    expect(screen.getByText("The mouth is small.")).toBeInTheDocument();
    expect(calls.some((c) => c.path === "/history" && c.init.method === "POST")).toBe(false);
    await user.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(calls.some((c) => c.path === "/history" && c.init.method === "POST")).toBe(true));
  });

  it("shows the server's reason when a video fails", async () => {
    mockApi({
      ...models,
      ...noHistory,
      "POST /lipreading/predict": () => json({ error: { code: "no_face", message: "No face was found." } }, 422),
    });
    render(<LipStudio />);
    const user = await addVideo();
    await user.click(screen.getByRole("button", { name: "Read lips" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("No face was found.");
  });

  it("says when the model isn't trained", async () => {
    mockApi({ ...noHistory, "GET /models/status": () => json({ models: [status("lip", "not_trained", "Train it first.")] }) });
    render(<LipStudio />);
    expect(await screen.findByText("lip model hasn't been trained yet")).toBeInTheDocument();
  });
});

describe("dashboard", () => {
  const usage = { "GET /history/stats": () => json({ counts: { sign: 7, lip: 0, speech: 0, fusion: 0, practice: 2 } }) };

  it("reports model states and real usage", async () => {
    mockApi({
      ...usage,
      ...noHistory,
      "GET /health": () => json({ status: "ok" }),
      "GET /models/status": () => json({ models: [status("sign", "ready"), status("lip", "not_trained")] }),
    });
    render(<Dashboard />);
    expect(await screen.findByText("Ready")).toBeInTheDocument();
    expect(screen.getByText("Not trained yet")).toBeInTheDocument();
    expect(await screen.findByText("7")).toBeInTheDocument();
    expect(screen.getByText("Nothing here yet")).toBeInTheDocument();
  });

  it("recovers from a failed load", async () => {
    let up = false;
    mockApi({
      ...usage,
      ...noHistory,
      "GET /health": () => json({ status: "ok" }),
      "GET /models/status": () =>
        up ? json({ models: [status("sign", "ready")] }) : json({ error: { code: "x", message: "Starting up." } }, 503),
    });
    render(<Dashboard />);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Starting up.");
    up = true;
    await userEvent.click(within(alert).getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("Ready")).toBeInTheDocument();
  });

  it("asks before deleting data", async () => {
    const calls = mockApi({
      ...usage,
      ...noHistory,
      "GET /health": () => json({ status: "ok" }),
      "GET /models/status": () => json({ models: [] }),
      "DELETE /history": () => new Response(null, { status: 204 }),
    });
    render(<Dashboard />);
    await userEvent.click(screen.getByRole("button", { name: "Delete my data" }));
    expect(calls.some((c) => c.init.method === "DELETE")).toBe(false);
    await userEvent.click(await screen.findByRole("button", { name: "Delete everything" }));
    await waitFor(() => expect(calls.some((c) => c.init.method === "DELETE")).toBe(true));
  });
});

describe("insights", () => {
  it("shows no numbers when nothing is trained", async () => {
    mockApi({
      "GET /analytics/metrics": () => json({ models: [], practice: {} }),
      "GET /analytics/model-comparison": () => json({ comparisons: [] }),
    });
    const { container } = render(<Insights />);
    expect(await screen.findByText("Sign recognition hasn't been trained yet")).toBeInTheDocument();
    expect(container.textContent).not.toMatch(/\d+(\.\d+)?%/);
  });
});

describe("dictionary", () => {
  const item = (id: string, label: string, category: string) => ({ id, label, category, hands: 1, duration_seconds: 2, evaluable: true });
  it("filters by search and category", async () => {
    mockApi({
      "GET /learning/vocabulary": () =>
        json({ items: [item("dog", "Dog", "Animals"), item("red", "Red", "Colours")], categories: ["Animals", "Colours"] }),
      "GET /learning/progress": () => json({ progress: [], recent: [], signs_practised: 0, signs_passed: 0, vocabulary_size: 2 }),
    });
    render(<Learn />);
    await screen.findByRole("button", { name: /Dog/ });
    await userEvent.click(screen.getByRole("button", { name: "Colours" }));
    expect(screen.queryByRole("button", { name: /Dog/ })).toBeNull();
    await userEvent.type(screen.getByRole("searchbox"), "zzz");
    expect(await screen.findByText("No matching signs")).toBeInTheDocument();
  });
});
