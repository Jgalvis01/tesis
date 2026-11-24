import { expect, type Page } from "@playwright/test";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

export const HERE = dirname(fileURLToPath(import.meta.url));
export const ASSETS = join(HERE, "assets");
export const FIXTURES = join(HERE, "fixtures");
export const FIXTURES_JSON = join(FIXTURES, "fixtures.json");
export const hasFixtures = existsSync(FIXTURES_JSON);
export const RAW_HAM = join(HERE, "..", "..", "preprocessing", "data", "raw", "ham10000");
export const SPLIT_CSV = join(HERE, "..", "..", "training", "splits", "ham10000_grouped_seed42.csv");

export function loadFixtures() {
  return JSON.parse(readFileSync(FIXTURES_JSON, "utf8"));
}

/** Errores de consola y de página (incluidas las violaciones de CSP). */
export function watchConsole(page: Page) {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  return errors;
}

export async function openApp(page: Page, path = "/#analisis") {
  await page.goto(path);
  await expect(page.getByTestId("model-status")).toContainText("Modelo listo", { timeout: 90_000 });
}

export async function processAll(page: Page, expected: number) {
  await page.getByTestId("process").click();
  await expect(page.getByTestId("result-row")).toHaveCount(Math.min(expected, 50), { timeout: 10 * 60_000 });
  await expect(page.getByTestId("process")).toBeVisible({ timeout: 10 * 60_000 });
}

export async function rows(page: Page) {
  return page.getByTestId("result-row").evaluateAll((els) =>
    els.map((e) => ({
      name: e.getAttribute("data-name")!,
      path: e.getAttribute("data-path")!,
      suspect: e.getAttribute("data-suspect") === "si",
      pMel: Number(e.getAttribute("data-pmel")),
      cls: e.getAttribute("data-cls")!,
      top: e.getAttribute("data-top")!,
      clasificacion: (e.querySelector('[data-testid="cell-clasificacion"]')?.textContent ?? "").trim(),
      low: e.getAttribute("data-low") === "si",
      ms: Number(e.getAttribute("data-ms")),
    })),
  );
}
