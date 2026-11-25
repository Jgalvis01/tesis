// Accesibilidad (Adenda v8.0 §6): axe-core en los estados principales de la interfaz. Criterio: 0 violaciones
// graves (serious) o críticas (critical). Incluye las reglas WCAG 2.0/2.1/2.2 A y AA (contraste incluido).
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { ASSETS, HERE, openApp, processAll } from "./helpers";

const REPORT = join(HERE, "..", "..", "docs", "resultados", "app_web_accesibilidad.md");
const TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa", "best-practice"];

interface StateResult {
  state: string;
  violations: { id: string; impact: string | null; help: string; nodes: number }[];
  passes: number;
}
const results: StateResult[] = [];

async function audit(page: Page, state: string) {
  const r = await new AxeBuilder({ page }).withTags(TAGS).analyze();
  results.push({
    state,
    violations: r.violations.map((v) => ({ id: v.id, impact: v.impact ?? null, help: v.help, nodes: v.nodes.length })),
    passes: r.passes.length,
  });
  return r;
}

function writeReport() {
  const lines = ["# Accesibilidad de la app web (axe-core)", "", `Generado: ${new Date().toISOString()} · Chromium · reglas: ${TAGS.join(", ")}`, ""];
  lines.push("| Estado | Reglas que pasan | Violaciones (todas) | Graves o críticas |", "|---|---|---|---|");
  for (const r of results) {
    const serious = r.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
    lines.push(`| ${r.state} | ${r.passes} | ${r.violations.length} | ${serious.length} |`);
  }
  const all = results.flatMap((r) => r.violations.map((v) => ({ ...v, state: r.state })));
  if (all.length) {
    lines.push("", "Detalle de las violaciones:", "", "| Estado | Regla | Impacto | Descripción | Nodos |", "|---|---|---|---|---|");
    for (const v of all) lines.push(`| ${v.state} | \`${v.id}\` | ${v.impact} | ${v.help} | ${v.nodes} |`);
  } else lines.push("", "Sin violaciones en ningún estado.");
  mkdirSync(join(REPORT, ".."), { recursive: true });
  writeFileSync(REPORT, lines.join("\n") + "\n", "utf8");
}

const serious = (r: Awaited<ReturnType<typeof audit>>) => r.violations.filter((v) => v.impact === "serious" || v.impact === "critical");

test("estados principales sin violaciones graves o críticas", async ({ page, browser }) => {
  test.setTimeout(5 * 60_000);
  try {
    await auditStates(page, browser);
  } finally {
    writeReport();
  }
});

async function auditStates(page: Page, browser: import("@playwright/test").Browser) {
  // Las animaciones de entrada cambian la opacidad durante ~1 s; axe mide el estado final (sin movimiento).
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1 })).toContainText("melanoma");
  expect(serious(await audit(page, "Página de inicio"))).toEqual([]);

  await openApp(page);
  expect(serious(await audit(page, "Análisis (modelo listo)"))).toEqual([]);

  await page.getByTestId("input-multi").setInputFiles(["sintetica_01.jpg", "sintetica_02.png", "sintetica_04.webp", "danada.jpg"].map((f) => join(ASSETS, f)));
  await page.getByTestId("input-folder").setInputFiles(join(ASSETS, "carpeta"));
  await page.getByText(/Ver 1 archivo rechazado/).click();
  expect(serious(await audit(page, "Carga con rechazos desplegados"))).toEqual([]);

  await processAll(page, 6);
  expect(serious(await audit(page, "Resultados"))).toEqual([]);

  await page.getByTestId("filter-suspect").check();
  await page.getByTestId("filter-suspect").uncheck();
  await page.locator('[data-testid="result-row"] .file-name').first().click();
  await expect(page.getByTestId("detail").getByAltText(/Imagen preprocesada/)).toBeVisible({ timeout: 30_000 });
  expect(serious(await audit(page, "Detalle de una imagen"))).toEqual([]);
  await page.keyboard.press("Escape");

  await page.goto("/#acerca");
  await expect(page.getByRole("heading", { level: 1, name: "Cómo funciona el sistema" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Acerca del modelo" })).toBeVisible();
  expect(serious(await audit(page, "Acerca del modelo"))).toEqual([]);

  const mobileCtx = await browser.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: "reduce" });
  const mobile = await mobileCtx.newPage();
  await openApp(mobile);
  await mobile.getByTestId("input-multi").setInputFiles(["sintetica_01.jpg", "sintetica_02.png"].map((f) => join(ASSETS, f)));
  await processAll(mobile, 2);
  expect(serious(await audit(mobile, "Resultados en móvil (390 px)"))).toEqual([]);
  expect(await mobile.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await mobileCtx.close();
}

test("navegable con teclado: foco visible y orden lógico", async ({ page }) => {
  await openApp(page);
  await page.keyboard.press("Tab");
  await expect(page.getByRole("link", { name: "Saltar al contenido" })).toBeFocused();
  const focusOrder: string[] = [];
  for (let i = 0; i < 16; i++) {
    await page.keyboard.press("Tab");
    focusOrder.push(await page.evaluate(() => (document.activeElement as HTMLElement)?.innerText || (document.activeElement as HTMLInputElement)?.value || ""));
  }
  expect(focusOrder.join("|").toLowerCase()).toContain("seleccionar imagen");
  // El foco es visible (box-shadow del anillo de foco).
  const ring = await page.evaluate(() => getComputedStyle(document.activeElement as Element).boxShadow);
  expect(ring).not.toBe("none");
});
