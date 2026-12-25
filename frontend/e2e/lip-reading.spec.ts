import { expect, mockApi, test } from "./fixtures";

const result = {
  text: "PLACE BLUE AT F NINE NOW",
  confidence: 0.9,
  reliable: true,
  message: "Read with good confidence.",
  model: "lip-test",
  processing_ms: 900,
  mouth_preview: [],
  quality: { duration_seconds: 3, frames: 75, face_visible: 1, warnings: [] },
};
const video = (name: string, bytes = 2000) => ({ name, mimeType: "video/mp4", buffer: Buffer.alloc(bytes, 1) });

test("an unsupported file is refused before any upload", async ({ page }) => {
  await mockApi(page);
  let uploads = 0;
  page.on("request", (request) => (uploads += Number(request.url().includes("/lipreading/"))));
  await page.goto("/lip-reading");
  await page.getByLabel("Choose a video").setInputFiles(video("notes.pdf"));
  await expect(page.getByText(/file type isn't supported/)).toBeVisible();
  expect(uploads).toBe(0);
});

test("processing is shown, then the transcription", async ({ page }) => {
  await mockApi(page, { "POST /lipreading/predict": { body: result, delay: 1500 } });
  await page.goto("/lip-reading");
  await page.getByLabel("Choose a video").setInputFiles(video("clip.mp4"));
  await page.getByRole("button", { name: "Read lips" }).click();
  await expect(page.getByText(/Processing ·/)).toBeVisible();
  await expect(page.getByText(result.text, { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Save" }).click();
  await expect(page.getByRole("button", { name: "Saved" })).toBeDisabled();
});

test("processing can be cancelled", async ({ page }) => {
  await mockApi(page, { "POST /lipreading/predict": { body: result, delay: 4000 } });
  await page.goto("/lip-reading");
  await page.getByLabel("Choose a video").setInputFiles(video("clip.mp4"));
  await page.getByRole("button", { name: "Read lips" }).click();
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByRole("button", { name: "Read lips" })).toBeVisible();
  await expect(page.getByText(result.text, { exact: true })).toHaveCount(0);
});

test("the server's reason for a failure is shown", async ({ page }) => {
  await mockApi(page, {
    "POST /lipreading/predict": { status: 422, body: { error: { code: "no_face", message: "No face was found in this video." } } },
  });
  await page.goto("/lip-reading");
  await page.getByLabel("Choose a video").setInputFiles(video("clip.mp4"));
  await page.getByRole("button", { name: "Read lips" }).click();
  await expect(page.getByText("No face was found in this video.")).toBeVisible();
});
