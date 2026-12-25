import { expect, mockApi, test } from "./fixtures";

test("landing page loads and leads into the app", async ({ page }) => {
  await mockApi(page);
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Communication Without Barriers.");
  await page.getByRole("link", { name: "Open app" }).click();
  await expect(page).toHaveURL(/dashboard/);
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
});

const PAGES = {
  dashboard: "What would you like to do?",
  translate: "Sign translator",
  "lip-reading": "Lip reading",
  multimodal: "Combined input",
  converse: "Conversation",
  learn: "Learn ISL",
  insights: "Model insights",
  about: "How SilentBridge works",
};
for (const [path, heading] of Object.entries(PAGES)) {
  test(`${path} loads without sideways scrolling`, async ({ page }) => {
    await mockApi(page);
    await page.goto(`/${path}`);
    await expect(page.getByRole("heading", { level: 1 })).toHaveText(heading);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    expect(overflow).toBeLessThanOrEqual(0);
  });
}

test("dashboard shows the state of each model", async ({ page }) => {
  await mockApi(page);
  await page.goto("/dashboard");
  await expect(page.getByText("Server running normally")).toBeVisible();
  await expect(page.getByText("Ready", { exact: true })).toHaveCount(4);
});

test("an API failure is explained and can be retried", async ({ page }) => {
  await mockApi(page, { "GET /models/status": { status: 503, body: { error: { code: "x", message: "The server is starting." } } } });
  await page.goto("/dashboard");
  const alert = page.getByRole("alert").filter({ hasText: "The server is starting." });
  await expect(alert).toBeVisible();
  await mockApi(page);
  await alert.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByText("Ready", { exact: true })).toHaveCount(4);
});

test("an unreachable server is explained", async ({ page }) => {
  await page.route(/:8000/, (route) => route.abort());
  await page.goto("/learn");
  await expect(page.getByText(/Can't reach the SilentBridge server/)).toBeVisible();
});

test("the theme can be switched and is remembered", async ({ page }) => {
  await mockApi(page);
  await page.emulateMedia({ colorScheme: "light" });
  await page.goto("/about");
  await page.getByRole("button", { name: "Switch between light and dark" }).filter({ visible: true }).click();
  await expect(page.locator("html")).toHaveClass(/dark/);
  await page.reload();
  await expect(page.locator("html")).toHaveClass(/dark/);
});

test("the dictionary opens a sign for practice", async ({ page }) => {
  const frame = new Array(150).fill(0.1);
  await mockApi(page, {
    "GET /learning/vocabulary/dog/reference": {
      body: {
        sign: { id: "dog", label: "Dog", category: "Animals", hands: 2, duration_seconds: 2, evaluable: true },
        frames: Array.from({ length: 32 }, () => frame),
        hands_present: Array.from({ length: 32 }, () => [true, true]),
        source: "test",
      },
    },
  });
  await page.goto("/learn");
  await page.getByRole("button", { name: /Dog/ }).click();
  await expect(page.getByRole("img", { name: "Moving figure showing the sign for Dog" })).toBeVisible();
  await page.getByRole("button", { name: "All signs" }).click();
  await expect(page.getByRole("searchbox")).toBeVisible();
});
