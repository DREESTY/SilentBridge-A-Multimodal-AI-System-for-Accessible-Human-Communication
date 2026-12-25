import { defineConfig, devices } from "@playwright/test";

const port = 3100;
// Set PLAYWRIGHT_CHROMIUM to reuse a browser that is already installed.
const executablePath = process.env.PLAYWRIGHT_CHROMIUM;
const fakeCamera = ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"];

export default defineConfig({
  testDir: "e2e",
  timeout: 45_000,
  workers: 2,
  forbidOnly: Boolean(process.env.CI),
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["github"], ["html", { open: "never" }]] : "list",
  use: { baseURL: `http://localhost:${port}`, trace: "retain-on-failure" },
  projects: [
    {
      name: "desktop",
      use: { ...devices["Desktop Chrome"], launchOptions: { executablePath, args: fakeCamera } },
      testIgnore: /denied/,
    },
    {
      name: "mobile",
      use: { ...devices["Pixel 7"], launchOptions: { executablePath, args: fakeCamera } },
      testMatch: /pages/,
    },
    // This browser answers the camera prompt with “Block”.
    {
      name: "camera-denied",
      use: { ...devices["Desktop Chrome"], launchOptions: { executablePath, args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream=deny"] } },
      testMatch: /denied/,
    },
  ],
  webServer: {
    command: `npx next start --port ${port}`,
    url: `http://localhost:${port}`,
    reuseExistingServer: !process.env.CI,
    timeout: 60_000,
  },
});
