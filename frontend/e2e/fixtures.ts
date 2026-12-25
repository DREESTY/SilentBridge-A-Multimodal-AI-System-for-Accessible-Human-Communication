import { test as base, expect, type Page } from "@playwright/test";

/**
 * These tests check the interface, so the API is replaced with canned answers
 * in its documented format. The real API has its own tests in backend/tests.
 */
type Answer = { status?: number; body?: unknown; delay?: number };
export type Answers = Record<string, Answer>;

const models = ["sign", "lip", "fusion", "speech"].map((task) => ({
  task,
  label: { sign: "Sign recognition", lip: "Lip reading", fusion: "Multimodal fusion", speech: "Speech recognition" }[task],
  state: "ready",
  detail: "Test detail",
  model: `${task}-test`,
  version: "1.0.0",
  kind: "trained_here",
}));

const DEFAULTS: Answers = {
  "GET /health": { body: { status: "ok", version: "test", environment: "test", database: "ok" } },
  "GET /models/status": { body: { models } },
  "GET /history": { body: { items: [], total: 0 } },
  "GET /history/stats": { body: { counts: { sign: 0, lip: 0, speech: 0, fusion: 0, practice: 0 } } },
  "GET /learning/vocabulary": {
    body: {
      items: [
        { id: "dog", label: "Dog", category: "Animals", hands: 2, duration_seconds: 2, evaluable: true },
        { id: "red", label: "Red", category: "Colours", hands: 1, duration_seconds: 1.5, evaluable: true },
      ],
      categories: ["Animals", "Colours"],
    },
  },
  "GET /learning/progress": { body: { progress: [], recent: [], signs_practised: 0, signs_passed: 0, vocabulary_size: 2 } },
  "GET /analytics/metrics": { body: { models: [], practice: {} } },
  "GET /analytics/model-comparison": { body: { comparisons: [] } },
  "GET /analytics/confusion": { status: 404, body: { error: { code: "not_evaluated", message: "Not evaluated yet." } } },
  "POST /history": { status: 201, body: { id: 1 } },
};

export async function mockApi(page: Page, answers: Answers = {}) {
  const table = { ...DEFAULTS, ...answers };
  await page.route(/:8000\/api\//, async (route) => {
    const request = route.request();
    const cors = { "access-control-allow-origin": "*", "access-control-allow-headers": "*", "access-control-allow-methods": "*" };
    if (request.method() === "OPTIONS") return route.fulfill({ status: 204, headers: cors });
    const path = new URL(request.url()).pathname.replace("/api", "");
    const answer = table[`${request.method()} ${path}`];
    if (!answer) return route.fulfill({ status: 501, headers: cors, json: { error: { code: "unmocked", message: path } } });
    if (answer.delay) await new Promise((resolve) => setTimeout(resolve, answer.delay));
    await route.fulfill({ status: answer.status ?? 200, headers: cors, json: answer.body ?? {} });
  });
}

/** Every test fails if the page throws. */
export const test = base.extend<{ noCrashes: void }>({
  noCrashes: [
    async ({ page }, use) => {
      const errors: string[] = [];
      page.on("pageerror", (error) => errors.push(error.message));
      await use();
      expect(errors).toEqual([]);
    },
    { auto: true },
  ],
});
export { expect };
