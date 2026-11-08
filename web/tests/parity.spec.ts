// Paridad JS ↔ Python (Adenda v8.0 §4.2) sobre los 120 fixtures de `web/tests/fixtures/`
// (generados con training/scripts/make_parity_fixtures.py; no se versionan).
//
// Criterios (no se ajustan):
//   Por etapa (resize, mediano, vello, CLAHE), en uint8: diferencia absoluta media por píxel ≤ 1.0 y p99 ≤ 10.
//   Modelo: |Δp_cal[mel]| ≤ 0.02 en ≥ 95% de las imágenes; clase final igual en ≥ 97%; decisión de melanoma
//   igual en ≥ 97% en cada modo.
// Los criterios por etapa se evalúan sobre todos los píxeles de los 120 fixtures juntos (acumulado: pipeline JS
// completo desde el JPEG). El reporte añade, como diagnóstico, cuántas imágenes los incumplen por separado y la
// paridad aislada de cada etapa (etapa JS aplicada a la salida de Python de la etapa anterior).
import { test, expect } from "@playwright/test";
import { existsSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { calibrate, decide, argmax } from "../src/lib/postprocess";

const here = dirname(fileURLToPath(import.meta.url));
const FIXTURES_JSON = join(here, "fixtures", "fixtures.json");
const MANIFEST = join(here, "..", "public", "models", "model_manifest.json");
const REPORT_DIR = join(here, "..", "..", "docs", "resultados");
const STAGES = ["resize", "median", "hair", "clahe"] as const;
const STAGE_ES: Record<string, string> = {
  decoded: "Decodificación JPEG (diagnóstico)",
  resize: "Redimensionado con padding",
  median: "Filtro de mediana",
  hair: "Eliminación de vello",
  clahe: "CLAHE",
};
const C = { stageMae: 1.0, stageP99: 10, dMel: 0.02, dMelFrac: 0.95, classFrac: 0.97, melFrac: 0.97 };

interface DiffStats {
  sizeMatch: boolean;
  hist: number[];
  n: number;
  mae: number;
  p99: number;
  max: number;
  pixelsChanged: number;
}
interface FixtureResult {
  id: string;
  cumulative: Record<string, DiffStats>;
  isolated: Record<string, DiffStats>;
  control: DiffStats;
  probsJs: number[];
  probsJsOnPyInput: number[];
  ms: number;
}

function pooled(list: DiffStats[]) {
  const hist = new Array<number>(256).fill(0);
  let n = 0;
  let sum = 0;
  for (const s of list) {
    if (!s.sizeMatch) continue;
    n += s.n;
    s.hist.forEach((c, v) => {
      hist[v] += c;
      sum += c * v;
    });
  }
  let acc = 0;
  let p99 = 255;
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc >= Math.ceil(0.99 * n)) {
      p99 = v;
      break;
    }
  }
  let max = 0;
  for (let v = 255; v >= 0; v--) if (hist[v]) { max = v; break; }
  const exact = n ? hist[0] / n : NaN;
  return { n, mae: n ? sum / n : NaN, p99, max, exact, sizeMismatch: list.filter((s) => !s.sizeMatch).length };
}

const f = (x: number, d = 3) => (Number.isFinite(x) ? x.toFixed(d) : "—");
const pct = (x: number, d = 1) => `${(100 * x).toFixed(d)}%`;
const ok = (b: boolean) => (b ? "✅" : "❌");

test.skip(!existsSync(FIXTURES_JSON), "Faltan los fixtures (training/scripts/make_parity_fixtures.py)");

test("paridad JS ↔ Python en los 120 fixtures", async ({ page, browser }) => {
  test.setTimeout(60 * 60 * 1000);
  const fixtures = JSON.parse(readFileSync(FIXTURES_JSON, "utf8"));
  const manifest = JSON.parse(readFileSync(MANIFEST, "utf8"));
  expect(fixtures.model.sha256).toBe(manifest.sha256);
  const T: number = manifest.temperature;
  const mel: number = manifest.mel_index;
  const thresholds: Record<string, number> = manifest.thresholds;
  const codes: string[] = manifest.classes.map((c: { code: string }) => c.code);

  const consoleErrors: string[] = [];
  page.on("console", (m) => m.type() === "error" && consoleErrors.push(m.text()));
  page.on("pageerror", (e) => consoleErrors.push(String(e)));
  await page.goto("/tests/parity/index.html");
  const info = await page.evaluate(() => (window as any).parity.ready);

  const results: FixtureResult[] = [];
  for (const item of fixtures.items) {
    const r: FixtureResult = await page.evaluate((id) => (window as any).parity.runFixture(id), item.image_id);
    results.push(r);
  }

  // ---- Etapas ----
  const stageRows = (["decoded", ...STAGES] as string[]).map((s) => {
    const cum = pooled(results.map((r) => r.cumulative[s]));
    const iso = s === "decoded" ? null : pooled(results.map((r) => r.isolated[s]));
    const perImageFail = results.filter((r) => !(r.cumulative[s].mae <= C.stageMae && r.cumulative[s].p99 <= C.stageP99)).length;
    const worst = [...results].sort((a, b) => b.cumulative[s].mae - a.cumulative[s].mae)[0];
    const pass = s === "decoded" ? null : cum.mae <= C.stageMae && cum.p99 <= C.stageP99 && cum.sizeMismatch === 0;
    return { s, cum, iso, perImageFail, worst, pass };
  });
  const stagesPass = stageRows.every((r) => r.pass !== false);
  const control = pooled(results.map((r) => r.control));
  const controlOk = control.mae > 0.5 && control.exact < 0.99;

  // ---- Modelo ----
  const rows = fixtures.items.map((it: any, i: number) => {
    const r = results[i];
    const pcJs = calibrate(r.probsJs, T);
    const pcPy: number[] = it.probs_calibrated;
    const modes = Object.fromEntries(
      Object.entries(thresholds).map(([m, t]) => {
        const dj = decide(pcJs, t, mel);
        const dp = decide(pcPy, t, mel);
        return [m, { same: dj === dp, melSame: (dj === mel) === (dp === mel), js: dj, py: dp }];
      }),
    );
    const dModelOnly = Math.max(...r.probsJsOnPyInput.map((p, k) => Math.abs(p - it.probs_raw[k])));
    return {
      id: it.image_id,
      true: it.true_class,
      dMel: Math.abs(pcJs[mel] - pcPy[mel]),
      pMelJs: pcJs[mel],
      pMelPy: pcPy[mel],
      argmaxSame: argmax(pcJs) === argmax(pcPy),
      modes,
      dModelOnly,
      r,
    };
  });
  const n = rows.length;
  const fracDMel = rows.filter((x: any) => x.dMel <= C.dMel).length / n;
  const modeStats = Object.keys(thresholds).map((m) => ({
    m,
    t: thresholds[m],
    classFrac: rows.filter((x: any) => x.modes[m].same).length / n,
    melFrac: rows.filter((x: any) => x.modes[m].melSame).length / n,
  }));
  const argmaxFrac = rows.filter((x: any) => x.argmaxSame).length / n;
  const modelOnlyMax = Math.max(...rows.map((x: any) => x.dModelOnly));
  const modelPass =
    fracDMel >= C.dMelFrac && modeStats.every((s) => s.classFrac >= C.classFrac && s.melFrac >= C.melFrac);
  const pass = stagesPass && modelPass && controlOk;
  const browserName = browser.browserType().name();
  const REPORT = join(REPORT_DIR, browserName === "chromium" ? "app_web_paridad.md" : `app_web_paridad_${browserName}.md`);

  // ---- Reporte ----
  const worst = [...rows].sort((a: any, b: any) => b.dMel - a.dMel).slice(0, 10);
  const meanMs = results.reduce((s, r) => s + r.ms, 0) / n;
  const lines: string[] = [];
  lines.push("# Paridad JS ↔ Python de la app web (Adenda v8.0 §4.2)", "");
  lines.push(`Generado: ${new Date().toISOString()} · Resultado global: **${pass ? "CUMPLE" : "NO CUMPLE"}**`, "");
  lines.push("## Entorno", "");
  lines.push("| | Python (referencia) | Navegador |", "|---|---|---|");
  lines.push(`| OpenCV | ${fixtures.opencv_version} (opencv-python) | ${info.opencvVersion} (OpenCV.js, @techstark/opencv-js) |`);
  lines.push(`| onnxruntime | ${fixtures.onnxruntime_version} (CPU) | ${info.ortVersion} (onnxruntime-web, WASM, ${info.threads} hilo(s), crossOriginIsolated=${info.crossOriginIsolated}) |`);
  lines.push(`| Decodificador JPEG | cv2.imread (libjpeg-turbo) | ${browser.browserType().name()} ${browser.version()} (createImageBitmap) |`);
  lines.push(`| Modelo | ${fixtures.model.file} · SHA-256 ${fixtures.model.sha256.slice(0, 16)}… | mismo archivo |`, "");
  lines.push(`Fixtures: ${n} imágenes crudas de **train** (semilla ${fixtures.sampling.seed}, ≥ ${fixtures.sampling.min_per_class} por clase): ${Object.entries(fixtures.sampling.per_class).map(([k, v]) => `${k} ${v}`).join(", ")}.`, "");

  lines.push("## Preprocesamiento por etapa", "");
  lines.push("Acumulado: pipeline JS completo desde el JPEG frente a la salida de Python de esa etapa. Criterio sobre todos los píxeles de los 120 fixtures: MAE ≤ 1.0 y p99 ≤ 10 (uint8).", "");
  lines.push("| Etapa | MAE | p99 | Máx. | Elementos idénticos | Imágenes que incumplen por separado | Peor imagen (MAE) | Criterio |");
  lines.push("|---|---|---|---|---|---|---|---|");
  for (const r of stageRows) {
    lines.push(
      `| ${STAGE_ES[r.s]} | ${f(r.cum.mae)} | ${r.cum.p99} | ${r.cum.max} | ${pct(r.cum.exact, 2)} | ${r.perImageFail}/${n} | ${r.worst.id} (${f(r.worst.cumulative[r.s].mae)}) | ${r.pass === null ? "—" : ok(r.pass)} |`,
    );
  }
  lines.push("", "Aislado (diagnóstico): cada etapa JS aplicada a la salida de Python de la etapa anterior; mide el error que introduce cada etapa por sí sola.", "");
  lines.push("| Etapa | MAE | p99 | Máx. | Elementos idénticos |", "|---|---|---|---|---|");
  for (const r of stageRows) if (r.iso) lines.push(`| ${STAGE_ES[r.s]} | ${f(r.iso.mae)} | ${r.iso.p99} | ${r.iso.max} | ${pct(r.iso.exact, 2)} |`);

  lines.push("", `Control negativo (la prueba detecta diferencias): CLAHE de JS frente a la salida de vello de Python, MAE ${f(control.mae)}, elementos idénticos ${pct(control.exact, 2)} → ${controlOk ? "detecta la diferencia ✅" : "**no detecta la diferencia ❌ (comparación mal construida)**"}.`);

  lines.push("", "## Salida del modelo", "");
  lines.push("| Criterio | Exigido | Obtenido | |", "|---|---|---|---|");
  lines.push(`| \\|Δp_cal[mel]\\| ≤ 0.02 | ≥ 95% | ${pct(fracDMel)} (máx. ${Math.max(...rows.map((x: any) => x.dMel)).toExponential(2)}) | ${ok(fracDMel >= C.dMelFrac)} |`);
  for (const s of modeStats) {
    lines.push(`| Clase final igual, ${s.m} (t = ${s.t}) | ≥ 97% | ${pct(s.classFrac)} | ${ok(s.classFrac >= C.classFrac)} |`);
    lines.push(`| Decisión de melanoma igual, ${s.m} (t = ${s.t}) | ≥ 97% | ${pct(s.melFrac)} | ${ok(s.melFrac >= C.melFrac)} |`);
  }
  lines.push(`| \`argmax\` calibrado igual (informativo) | — | ${pct(argmaxFrac)} | |`);
  lines.push(`| Solo modelo: onnxruntime-web con la entrada exacta de Python, \\|Δp\\| máx. (informativo) | — | ${modelOnlyMax.toExponential(2)} | |`, "");

  lines.push("## Imágenes peor alineadas (por \\|Δp_cal[mel]\\|)", "");
  lines.push("| Imagen | Clase real | p_cal[mel] JS | p_cal[mel] Python | Δ | MAE resize / mediana / vello / CLAHE | Decisión igual (alta sens. / equil.) |");
  lines.push("|---|---|---|---|---|---|---|");
  for (const w of worst as any[]) {
    const maes = STAGES.map((s) => f(w.r.cumulative[s].mae, 2)).join(" / ");
    lines.push(
      `| ${w.id} | ${w.true} | ${f(w.pMelJs, 4)} | ${f(w.pMelPy, 4)} | ${w.dMel.toExponential(2)} | ${maes} | ${w.modes.alta_sensibilidad.melSame ? "sí" : "**no**"} / ${w.modes.equilibrado.melSame ? "sí" : "**no**"} |`,
    );
  }
  const changed = rows.filter((x: any) => Object.values(x.modes).some((m: any) => !m.same));
  if (changed.length) {
    lines.push("", "Imágenes con clase final distinta en algún modo:", "");
    for (const x of changed as any[]) {
      const d = Object.entries(x.modes).map(([m, v]: [string, any]) => `${m}: JS ${codes[v.js]} / Python ${codes[v.py]}`).join("; ");
      lines.push(`- ${x.id} (${x.true}): ${d}`);
    }
  }
  lines.push("", `Tiempo medio por imagen en esta prueba (decodificación + preprocesamiento con copia de etapas + inferencia): ${meanMs.toFixed(0)} ms. No es la medición de rendimiento de §5.3.`);
  if (consoleErrors.length) lines.push("", "Errores de consola:", "", ...consoleErrors.slice(0, 10).map((e) => `- ${e}`));
  mkdirSync(dirname(REPORT), { recursive: true });
  writeFileSync(REPORT, lines.join("\n") + "\n", "utf8");
  console.log(lines.join("\n"));

  expect(controlOk, "control negativo: la comparación debe detectar diferencias").toBe(true);
  expect(stagesPass, "paridad por etapa").toBe(true);
  expect(modelPass, "paridad de la salida del modelo").toBe(true);
});
