import { expect, mockApi, test } from "./fixtures";

test("the camera starts only on request and can be stopped", async ({ page }) => {
  await mockApi(page);
  await page.goto("/translate");
  await expect(page.getByRole("button", { name: "Stop camera" })).toHaveCount(0);
  await page.getByRole("button", { name: "Start camera" }).click();
  await expect(page.getByRole("button", { name: "Stop camera" })).toBeVisible();
  const tracks = await page.locator("video").evaluate((video: HTMLVideoElement) =>
    (video.srcObject as MediaStream).getTracks().map((track) => track.kind),
  );
  expect(tracks).toEqual(["video"]);
  await page.getByRole("button", { name: "Stop camera" }).click();
  await expect(page.getByRole("button", { name: "Start camera" })).toBeVisible();
});
