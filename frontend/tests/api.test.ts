import { describe, expect, it, vi } from "vitest";
import { api, ApiError, extension } from "@/services/api";
import { json, mockApi } from "./helpers";

describe("API client", () => {
  it("sends one stable anonymous id with every request", async () => {
    const calls = mockApi({ "GET /health": () => json({ status: "ok" }) });
    await api.health();
    await api.health();
    const ids = calls.map((c) => new Headers(c.init.headers).get("X-Client-Id"));
    expect(ids[0]).toMatch(/^[0-9a-f-]{36}$/);
    expect(ids[1]).toBe(ids[0]);
  });

  it("shows the server's own message for a failed request", async () => {
    mockApi({
      "POST /lipreading/predict": () => json({ error: { code: "no_face", message: "No face was found." } }, 422),
    });
    await expect(api.lipRead(new Blob(["x"], { type: "video/mp4" }))).rejects.toMatchObject({
      message: "No face was found.",
      code: "no_face",
      status: 422,
    });
  });

  it("copes with an error that isn't JSON", async () => {
    mockApi({ "GET /health": () => new Response("<html>Bad gateway</html>", { status: 502 }) });
    await expect(api.health()).rejects.toThrow("(502)");
  });

  it("explains when the server can't be reached", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    const error = await api.health().catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ code: "offline" });
  });

  it("lets a cancelled request stay a cancellation", async () => {
    const controller = new AbortController();
    controller.abort();
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new DOMException("Aborted", "AbortError")));
    await expect(api.lipRead(new Blob(["x"]), controller.signal)).rejects.toMatchObject({ name: "AbortError" });
  });

  it("leaves out inputs that weren't given", async () => {
    const calls = mockApi({ "POST /multimodal/predict": () => json({}) });
    await api.multimodal({ sign: { frames: [[0]], aspect_ratio: 1 }, lip: null });
    expect([...(calls[0]!.init.body as FormData).keys()]).toEqual(["sign_landmarks"]);
  });

  it("names recordings by their real format", () => {
    expect(extension("audio/mp4")).toBe(".m4a");
    expect(extension("video/mp4")).toBe(".mp4");
    expect(extension("video/webm;codecs=vp9")).toBe(".webm");
  });
});
