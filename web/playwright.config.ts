import { defineConfig, devices } from "@playwright/test";

const DEV_URL = "http://localhost:5173";
const PREVIEW_URL = "http://localhost:4173";

export default defineConfig({
  testDir: "tests",
  testMatch: ["**/*.spec.ts"],
  fullyParallel: false,
  workers: 1,
  reporter: [["list"]],
  timeout: 120_000,
  projects: [
    {
      // Paridad: servidor de desarrollo (sirve tests/parity y tests/fixtures), Chromium headless.
      name: "parity",
      testMatch: ["parity.spec.ts"],
      use: { ...devices["Desktop Chrome"], baseURL: DEV_URL, headless: true },
    },
    {
      // Informativo (no es criterio de §4.2): la misma paridad en Firefox.
      name: "parity-firefox",
      testMatch: ["parity.spec.ts"],
      use: { ...devices["Desktop Firefox"], baseURL: DEV_URL, headless: true },
    },
  ],
  webServer: [
    {
      command: "npm run dev -- --port 5173 --strictPort",
      url: DEV_URL,
      reuseExistingServer: true,
      timeout: 120_000,
    },
  ],
});

export { PREVIEW_URL };
