import { defineConfig, devices } from "@playwright/test";

// Start the API and web app first (`dev.ps1 demo` in the project root), then run `npm run test:e2e`.
export default defineConfig({
  testDir: "./tests",
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 2 : 0,
  workers: 1, // the demo API has a single analysis worker
  reporter: [["list"], ["html", { open: "never" }]],
  use: {
    baseURL: process.env.E2E_BASE_URL ?? "http://localhost:3000",
    trace: "retain-on-failure",
  },
  // Uses the installed Microsoft Edge, so no browser download is needed. Without Edge, point E2E_BROWSER_PATH at
  // another Chromium browser, such as /usr/bin/brave-browser.
  projects: [process.env.E2E_BROWSER_PATH
    ? { name: "chromium", use: { ...devices["Desktop Chrome"], launchOptions: { executablePath: process.env.E2E_BROWSER_PATH } } }
    : { name: "edge", use: { ...devices["Desktop Edge"], channel: "msedge" } }],
});
