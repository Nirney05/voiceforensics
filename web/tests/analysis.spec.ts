import { expect, test } from "@playwright/test";

test("analysis needs consent, then returns an estimate for the sample clip", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("link", { name: "Analyze sample" }).click();
  await expect(page.getByText("procedural-sample.wav", { exact: true })).toBeVisible();

  const run = page.getByRole("button", { name: "Run analysis" });
  await expect(run).toBeDisabled();
  await page.getByRole("checkbox", { name: /I have the right/ }).check();
  await page.getByRole("checkbox", { name: /I understand/ }).check();
  await run.click();

  await expect(page.getByRole("heading", { level: 1, name: /Likely genuine|Likely synthetic|Inconclusive/ })).toBeVisible({ timeout: 45_000 });
  await expect(page.getByRole("img", { name: "segment score timeline" })).toBeVisible();
  await expect(page.getByText("Audio deleted from the server.")).toBeVisible();
});
