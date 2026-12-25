import { expect, mockApi, test } from "./fixtures";

test("a refused camera is explained with a way forward", async ({ page }) => {
  await mockApi(page);
  await page.goto("/translate");
  await page.getByRole("button", { name: "Start camera" }).click();
  const alert = page.getByRole("alert").filter({ hasText: "Try again" });
  await expect(alert).toContainText("Camera access is blocked");
  await expect(alert.getByRole("button", { name: "Try again" })).toBeEnabled();
});
