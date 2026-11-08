// Rendimiento (§5.3) y memoria (§6) con imágenes reales de HAM10000 de **train** (locales, no se versionan; nunca test).
//   - Tiempo por imagen: medido en el worker (decodificación + preprocesamiento + inferencia), 50 imágenes.
//     Objetivo ≤ 1.5 s por imagen en un portátil común (WASM). Se reporta; no hace fallar la prueba.
//   - Memoria (solo Chromium: `performance.measureUserAgentSpecificMemory`, que incluye el worker y la memoria
//     WASM): 300 imágenes seguidas en una sola carga. Criterio: crecimiento ≤ 25 %.
import { expect, test, type Page } from "@playwright/test";
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { cpus, totalmem } from "node:os";
import { join } from "node:path";
import { HERE, openApp, RAW_HAM, rows, SPLIT_CSV } from "./helpers";

// Resultados parciales por navegador; scripts/merge-perf-report.mjs los une en docs/resultados/app_web_rendimiento.md.
const RESULTS_DIR = join(HERE, "..", "test-results", "perf");
const hasHam = existsSync(RAW_HAM) && existsSync(SPLIT_CSV);

function trainImages(n: number, offset = 0): string[] {
  const index = new Map<string, string>();
  for (const part of readdirSync(RAW_HAM)) {
    const dir = join(RAW_HAM, part);
    if (!part.startsWith("HAM10000_images")) continue;
    for (const f of readdirSync(dir)) index.set(f.replace(/\.jpg$/i, ""), join(dir, f));
  }
  const train = readFileSync(SPLIT_CSV, "utf8")
    .trim()
    .split(/\r?\n/)
    .slice(1)
    .map((l) => l.split(","))
    .filter((c) => c[3] === "train")
    .map((c) => c[0])
    .sort();
  // Muestra determinista y repartida: una de cada `step` imágenes de train.
  const step = Math.floor(train.length / (n + offset));
  return train
    .filter((_, i) => i % step === 0)
    .slice(offset, offset + n)
    .map((id) => index.get(id)!)
    .filter(Boolean);
}

async function memory(page: Page): Promise<number | null> {
  return page.evaluate(async () => {
    const p = performance as Performance & { measureUserAgentSpecificMemory?: () => Promise<{ bytes: number }> };
    if (!p.measureUserAgentSpecificMemory || !crossOriginIsolated) return null;
    return (await p.measureUserAgentSpecificMemory()).bytes;
  });
}

const stats = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  const q = (p: number) => s[Math.min(s.length - 1, Math.floor(p * (s.length - 1)))];
  return { n: s.length, mean: s.reduce((a, b) => a + b, 0) / s.length, median: q(0.5), p95: q(0.95), min: s[0], max: s[s.length - 1] };
};
const mb = (b: number) => `${(b / 1048576).toFixed(1)} MB`;

test.skip(!hasHam, "Faltan las imágenes crudas de HAM10000 (preprocessing/data/raw/ham10000)");

test("tiempo por imagen (50 imágenes de train)", async ({ page, browser }) => {
  test.setTimeout(15 * 60_000);
  const t0 = Date.now();
  await openApp(page);
  const modelReadyMs = Date.now() - t0;
  const files = trainImages(50);
  expect(files).toHaveLength(50);
  await page.getByTestId("input-multi").setInputFiles(files);
  await expect(page.getByTestId("count-valid")).toHaveText("50");
  const w0 = Date.now();
  await page.getByTestId("process").click();
  await expect(page.getByTestId("stat-total")).toHaveText("50", { timeout: 10 * 60_000 });
  const wall = Date.now() - w0;
  const info = await page.getByTestId("model-status").innerText();
  const s = stats((await rows(page)).map((r) => r.ms));
  const name = `${browser.browserType().name()} ${browser.version()}`;
  const ok = s.mean <= 1500;
  const lines = [
    `## Tiempo por imagen — ${name}`,
    "",
    `Equipo: ${cpus()[0]?.model ?? "?"} (${cpus().length} hilos lógicos), ${(totalmem() / 2 ** 30).toFixed(0)} GB de RAM; inferencia en CPU (WASM); ${info.replace(/\s+/g, " ")}.`,
    "",
    "| Medida | Valor |",
    "|---|---|",
    `| Carga inicial (abrir la página hasta «Modelo listo») | ${(modelReadyMs / 1000).toFixed(1)} s |`,
    `| Por imagen en el worker: media | **${s.mean.toFixed(0)} ms** |`,
    `| Por imagen: mediana / p95 / máx. | ${s.median} / ${s.p95} / ${s.max} ms |`,
    `| 50 imágenes, tiempo de pared (incluye la interfaz) | ${(wall / 1000).toFixed(1)} s (${(wall / 50).toFixed(0)} ms por imagen) |`,
    `| Objetivo ≤ 1.5 s por imagen | ${ok ? "✅ cumple" : "❌ no cumple"} |`,
    "",
  ];
  const file = join(RESULTS_DIR, `perf_${browser.browserType().name()}.md`);
  mkdirSync(RESULTS_DIR, { recursive: true });
  writeFileSync(file, lines.join("\n"), "utf8");
  console.log(lines.join("\n"));
});

test("memoria con 300 imágenes seguidas (Chromium)", async ({ page, browserName }) => {
  test.skip(browserName !== "chromium", "measureUserAgentSpecificMemory solo existe en Chromium");
  test.setTimeout(30 * 60_000);
  await openApp(page);
  const files = trainImages(300, 0);
  expect(files).toHaveLength(300);
  const m0 = await memory(page);
  expect(m0, "measureUserAgentSpecificMemory no disponible").not.toBeNull();
  await page.getByTestId("input-multi").setInputFiles(files);
  await expect(page.getByTestId("count-valid")).toHaveText("300");
  const w0 = Date.now();
  await page.getByTestId("process").click();
  await expect(page.getByTestId("progress-text")).toContainText(/\b(1\d|[2-9]\d|\d{3}) \/ 300/, { timeout: 5 * 60_000 });
  const tM10 = Date.now();
  const m10 = await memory(page);
  const m10Ms = Date.now() - tM10;
  await expect(page.getByTestId("stat-total")).toHaveText("300", { timeout: 25 * 60_000 });
  const wall = Date.now() - w0;
  const perImage = stats((await rows(page)).map((r) => r.ms));
  const tEnd = Date.now();
  const mEnd = await memory(page);
  const mEndMs = Date.now() - tEnd;
  // Páginas de resultados: recorrerlas carga miniaturas; se mide también después, con «Nueva carga».
  await page.getByTestId("reset").click();
  const mReset = await memory(page);

  const g0 = (mEnd! - m0!) / m0!;
  const g10 = (mEnd! - m10!) / m10!;
  const pass = g0 <= 0.25;
  const lines = [
    "## Memoria con 300 imágenes seguidas — Chromium",
    "",
    "`performance.measureUserAgentSpecificMemory()` (página + worker + memoria WASM). 300 imágenes de train en una sola carga.",
    "",
    "| Momento | Memoria |",
    "|---|---|",
    `| Inicio (modelo cargado, antes de cargar imágenes) | ${mb(m0!)} |`,
    `| Tras las primeras ~10 imágenes | ${mb(m10!)} |`,
    `| Al terminar las 300 | ${mb(mEnd!)} |`,
    `| Tras «Nueva carga» | ${mb(mReset!)} |`,
    "",
    `Crecimiento inicio → final: **${(100 * g0).toFixed(1)} %** (criterio ≤ 25 %: ${pass ? "✅ cumple" : "❌ no cumple"}). Desde las primeras ~10 imágenes → final: ${(100 * g10).toFixed(1)} %.`,
    "",
    `Tiempo de pared de las 300 imágenes: ${(wall / 1000).toFixed(1)} s, que incluye la medición intermedia de memoria (${(m10Ms / 1000).toFixed(1)} s; la API espera a una recolección de basura). Tiempo por imagen en el worker (primeras 50 filas de la tabla): media ${perImage.mean.toFixed(0)} ms, mediana ${perImage.median} ms. La medición final tardó ${(mEndMs / 1000).toFixed(1)} s.`,
    "",
  ];
  mkdirSync(RESULTS_DIR, { recursive: true });
  writeFileSync(join(RESULTS_DIR, "memory_chromium.md"), lines.join("\n"), "utf8");
  console.log(lines.join("\n"));
  expect(g0, "crecimiento de memoria inicio → final").toBeLessThanOrEqual(0.25);
});
