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
  expect: { timeout: 15_000 },
  projects: [
    // Paridad (§4.2): servidor de desarrollo, que sirve tests/parity y tests/fixtures. Criterio en Chromium.
    {
      name: "parity",
      testMatch: ["parity.spec.ts"],
      use: { ...devices["Desktop Chrome"], baseURL: DEV_URL, headless: true },
    },
    // Informativo (no es criterio de §4.2): la misma paridad en Firefox.
    {
      name: "parity-firefox",
      testMatch: ["parity.spec.ts"],
      use: { ...devices["Desktop Firefox"], baseURL: DEV_URL, headless: true },
    },
    // E2E, accesibilidad y rendimiento: build de producción en `vite preview`, con las cabeceras de §5.4.
    {
      name: "e2e-chromium",
      testMatch: ["e2e.spec.ts"],
      use: { ...devices["Desktop Chrome"], baseURL: PREVIEW_URL, acceptDownloads: true },
    },
    {
      name: "e2e-firefox",
      testMatch: ["e2e.spec.ts"],
      use: { ...devices["Desktop Firefox"], baseURL: PREVIEW_URL, acceptDownloads: true },
    },
    {
      name: "a11y",
      testMatch: ["a11y.spec.ts"],
      use: { ...devices["Desktop Chrome"], baseURL: PREVIEW_URL },
    },
    {
      name: "perf-chromium",
      testMatch: ["perf.spec.ts"],
      // Chromium completo (headless nuevo): el «headless shell» no expone measureUserAgentSpecificMemory.
      use: { ...devices["Desktop Chrome"], baseURL: PREVIEW_URL, channel: "chromium" },
    },
    {
      name: "perf-firefox",
      testMatch: ["perf.spec.ts"],
      use: { ...devices["Desktop Firefox"], baseURL: PREVIEW_URL },
    },
  ],
  webServer: [
    {
      command: "npm run dev -- --port 5173 --strictPort",
      url: DEV_URL,
      reuseExistingServer: true,
      timeout: 120_000,
    },
    {
      // Requiere `npm run build` antes (los scripts test:e2e, test:a11y y test:perf lo hacen).
      command: "npx vite preview --port 4173 --strictPort",
      url: PREVIEW_URL,
      reuseExistingServer: true,
      timeout: 120_000,
    },
  ],
});
