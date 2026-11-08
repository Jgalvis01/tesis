// Pruebas de extremo a extremo (Adenda v8.0 §6) sobre el build de producción en `vite preview`, con las cabeceras
// de §5.4 y la CSP del worker (PARADA 3, opción A). Se ejecutan en Chromium y Firefox.
import { expect, test } from "@playwright/test";
import JSZip from "jszip";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { calibrate, decide } from "../src/lib/postprocess";
import { ASSETS, FIXTURES, hasFixtures, loadFixtures, openApp, processAll, rows, watchConsole } from "./helpers";

const img = (name: string) => join(ASSETS, name);
const asBuffer = (name: string, data: Buffer, mimeType: string) => ({ name, mimeType, buffer: data });

async function zipBuffer(files: Record<string, Buffer | string>): Promise<Buffer> {
  const z = new JSZip();
  for (const [p, d] of Object.entries(files)) z.file(p, d);
  return z.generateAsync({ type: "nodebuffer" });
}

test.describe("cabeceras y CSP", () => {
  test("index.html con CSP estricta, worker con su CSP y sin errores de CSP al procesar", async ({ page }) => {
    const errors = watchConsole(page);
    const workerCsp: string[] = [];
    page.on("response", (r) => {
      if (/\/assets\/inference\.worker-[\w-]+\.js$/.test(new URL(r.url()).pathname)) workerCsp.push(r.headers()["content-security-policy"] ?? "");
    });
    const resp = await page.goto("/");
    const csp = resp!.headers()["content-security-policy"];
    expect(csp).toContain("script-src 'self' 'wasm-unsafe-eval'");
    expect(csp).not.toContain("'unsafe-eval'");
    expect(resp!.headers()["cross-origin-embedder-policy"]).toBe("require-corp");
    expect(resp!.headers()["cross-origin-opener-policy"]).toBe("same-origin");
    expect(await page.evaluate(() => crossOriginIsolated)).toBe(true);

    await expect(page.getByTestId("model-status")).toContainText("Modelo listo", { timeout: 90_000 });
    expect(workerCsp.length).toBeGreaterThan(0);
    expect(workerCsp[0]).toContain("'unsafe-eval'");

    await page.getByTestId("input-single").setInputFiles(img("sintetica_01.jpg"));
    await processAll(page, 1);
    expect(errors.filter((e) => /content security policy|csp|unsafe-eval|refused/i.test(e))).toEqual([]);
    expect(errors).toEqual([]);
  });
});

test.describe("carga y análisis", () => {
  test("una imagen", async ({ page }) => {
    await openApp(page);
    await page.getByTestId("input-single").setInputFiles(img("sintetica_01.jpg"));
    await expect(page.getByTestId("count-valid")).toHaveText("1");
    await expect(page.getByTestId("count-rejected")).toHaveText("0");
    await processAll(page, 1);
    const r = await rows(page);
    expect(r).toHaveLength(1);
    expect(r[0].pMel).toBeGreaterThanOrEqual(0);
    expect(r[0].pMel).toBeLessThanOrEqual(1);
    await expect(page.getByTestId("stat-total")).toHaveText("1");
  });

  test("varias imágenes (JPG, PNG, BMP, WebP) y una dañada", async ({ page }) => {
    await openApp(page);
    await page
      .getByTestId("input-multi")
      .setInputFiles(["sintetica_01.jpg", "sintetica_02.png", "sintetica_03.bmp", "sintetica_04.webp", "danada.jpg"].map(img));
    await expect(page.getByTestId("count-valid")).toHaveText("5");
    await processAll(page, 4);
    expect((await rows(page)).map((r) => r.name).sort()).toEqual(["sintetica_01.jpg", "sintetica_02.png", "sintetica_03.bmp", "sintetica_04.webp"]);
    // La dañada pasa a rechazadas con su motivo.
    await expect(page.getByTestId("count-rejected")).toHaveText("1");
    await expect(page.getByTestId("stat-rejected")).toHaveText("1");
    await page.getByText(/Ver 1 archivo rechazado/).click();
    await expect(page.getByTestId("rejected-list")).toContainText("danada.jpg — No se pudo decodificar");
  });

  test("carpeta con subcarpetas", async ({ page }) => {
    await openApp(page);
    await page.getByTestId("input-folder").setInputFiles(join(ASSETS, "carpeta"));
    await expect(page.getByTestId("count-valid")).toHaveText("3");
    await expect(page.getByTestId("count-rejected")).toHaveText("1");
    await processAll(page, 3);
    const paths = (await rows(page)).map((r) => r.path).sort();
    expect(paths).toEqual(["carpeta/lesion_a.jpg", "carpeta/sub/lesion_b.jpg", "carpeta/sub/profundo/lesion_c.png"]);
    await page.getByText(/Ver 1 archivo rechazado/).click();
    await expect(page.getByTestId("rejected-list")).toContainText("notas.txt — Extensión no admitida");
  });

  test("ZIP con subcarpetas", async ({ page }) => {
    await openApp(page);
    const zip = await zipBuffer({
      "a.jpg": readFileSync(img("sintetica_01.jpg")),
      "sub/b.png": readFileSync(img("sintetica_02.png")),
      "sub/deep/c.webp": readFileSync(img("sintetica_04.webp")),
    });
    await page.getByTestId("input-zip").setInputFiles(asBuffer("lote.zip", zip, "application/zip"));
    await expect(page.getByTestId("count-valid")).toHaveText("3");
    await processAll(page, 3);
    expect((await rows(page)).map((r) => r.path).sort()).toEqual(["lote.zip/a.jpg", "lote.zip/sub/b.png", "lote.zip/sub/deep/c.webp"]);
  });

  test("ZIP con archivos no válidos", async ({ page }) => {
    await openApp(page);
    const zip = await zipBuffer({
      "ok.jpg": readFileSync(img("sintetica_01.jpg")),
      "notas.txt": "hola",
      "dentro.zip": await zipBuffer({ "x.jpg": readFileSync(img("sintetica_01.jpg")) }),
      "__MACOSX/._ok.jpg": "metadatos",
      ".oculto.jpg": readFileSync(img("sintetica_01.jpg")),
      "vacia.png": "",
    });
    await page.getByTestId("input-zip").setInputFiles(asBuffer("mixto.zip", zip, "application/zip"));
    await expect(page.getByTestId("count-valid")).toHaveText("1");
    await expect(page.getByTestId("count-rejected")).toHaveText("3");
    await page.getByText(/Ver 3 archivos rechazados/).click();
    const list = page.getByTestId("rejected-list");
    await expect(list).toContainText("notas.txt — Extensión no admitida");
    await expect(list).toContainText("dentro.zip — ZIP anidado");
    await expect(list).toContainText("vacia.png — Archivo vacío");
    await expect(list).not.toContainText("__MACOSX");
    await expect(list).not.toContainText(".oculto");
  });

  test("ZIP que no es ZIP: mensaje claro", async ({ page }) => {
    await openApp(page);
    await page.getByTestId("input-zip").setInputFiles(asBuffer("falso.zip", Buffer.from("no soy un zip"), "application/zip"));
    await expect(page.getByRole("alert")).toContainText("no es un ZIP válido");
  });
});

test.describe("modos, exportación, detalle y cancelación", () => {
  test("cambiar de modo recalcula sin volver a inferir", async ({ page }) => {
    await openApp(page);
    await page.getByTestId("input-multi").setInputFiles(["sintetica_01.jpg", "sintetica_02.png", "sintetica_03.bmp", "sintetica_04.webp"].map(img));
    await processAll(page, 4);
    await expect(page.getByTestId("mode-alta_sensibilidad")).toBeChecked();
    const before = await rows(page);
    const manifest = await (await page.request.get("/models/model_manifest.json")).json();
    for (const r of before) expect(r.suspect).toBe(r.pMel >= manifest.thresholds.alta_sensibilidad);

    await page.getByTestId("mode-equilibrado").check();
    await expect(page.getByText("umbral de melanoma 0,2")).toBeVisible();
    const after = await rows(page);
    for (const r of after) expect(r.suspect).toBe(r.pMel >= manifest.thresholds.equilibrado);
    // Mismas probabilidades: no se volvió a inferir.
    const byName = new Map(before.map((r) => [r.name, r.pMel]));
    for (const r of after) expect(r.pMel).toBe(byName.get(r.name));
    expect(after.filter((r) => r.suspect).length).toBeLessThanOrEqual(before.filter((r) => r.suspect).length);
  });

  test("exportar CSV y JSON", async ({ page }) => {
    await openApp(page);
    await page.getByTestId("input-multi").setInputFiles(["sintetica_01.jpg", "sintetica_02.png"].map(img));
    await processAll(page, 2);
    const [dl] = await Promise.all([page.waitForEvent("download"), page.getByTestId("export-csv").click()]);
    expect(dl.suggestedFilename()).toMatch(/^resultados_melanoma_\d{8}_\d{4}\.csv$/);
    const csv = readFileSync((await dl.path())!, "utf8").replace(/^﻿/, "");
    const lines = csv.trim().split(/\r\n/);
    expect(lines).toHaveLength(3);
    const header = lines[0].split(",");
    for (const col of [
      "archivo",
      "ruta",
      "modo",
      "umbral",
      "sospecha_melanoma",
      "clasificacion_regla",
      "clase_mayor_probabilidad",
      "p_cal_mel",
      "baja_confianza",
      "version_modelo",
      "fecha",
    ]) {
      expect(header).toContain(col);
    }
    const ui = await rows(page);
    const iMel = header.indexOf("p_cal_mel");
    const iName = header.indexOf("archivo");
    const iSus = header.indexOf("sospecha_melanoma");
    for (const l of lines.slice(1)) {
      const f = l.split(",");
      const r = ui.find((x) => x.name === f[iName])!;
      expect(Number(f[iMel])).toBeCloseTo(r.pMel, 5);
      expect(f[iSus]).toBe(r.suspect ? "si" : "no");
    }
    const [dj] = await Promise.all([page.waitForEvent("download"), page.getByTestId("export-json").click()]);
    const json = JSON.parse(readFileSync((await dj.path())!, "utf8"));
    expect(json.resultados).toHaveLength(2);
    expect(json.modo).toBe("alta_sensibilidad");
  });

  test("detalle con imagen preprocesada y barras por clase", async ({ page }) => {
    await openApp(page);
    await page.getByTestId("input-single").setInputFiles(img("sintetica_01.jpg"));
    await processAll(page, 1);
    await page.getByRole("button", { name: /Ver detalle de sintetica_01.jpg/ }).click();
    const d = page.getByTestId("detail");
    await expect(d).toBeVisible();
    await expect(d.getByAltText(/Imagen preprocesada/)).toBeVisible({ timeout: 30_000 });
    await expect(d.locator(".bars li")).toHaveCount(7);
    await expect(d.locator(".bar-threshold")).toHaveCount(1);
    await page.keyboard.press("Escape");
    await expect(d).toHaveCount(0);
  });

  test("cancelar a mitad del proceso y continuar", async ({ page }) => {
    await openApp(page);
    const data = readFileSync(img("sintetica_01.jpg"));
    const files = Array.from({ length: 40 }, (_, i) => asBuffer(`copia_${String(i).padStart(2, "0")}.jpg`, data, "image/jpeg"));
    await page.getByTestId("input-multi").setInputFiles(files);
    await expect(page.getByTestId("count-valid")).toHaveText("40");
    await page.getByTestId("process").click();
    await expect(page.getByTestId("progress-text")).toContainText(/\b[3-9] \/ 40|\b[1-3]\d \/ 40/, { timeout: 60_000 });
    await page.getByTestId("cancel").click();
    await expect(page.getByText(/Análisis cancelado/)).toBeVisible({ timeout: 30_000 });
    const done = Number(await page.getByTestId("stat-total").innerText());
    expect(done).toBeGreaterThan(0);
    expect(done).toBeLessThan(40);
    await expect(page.getByTestId("process")).toContainText(`Analizar las ${40 - done} restantes`);
    await page.getByTestId("process").click();
    await expect(page.getByTestId("stat-total")).toHaveText("40", { timeout: 5 * 60_000 });
  });

  test("Nueva carga limpia todo el estado", async ({ page }) => {
    await openApp(page);
    await page.getByTestId("input-multi").setInputFiles(["sintetica_01.jpg", "danada.jpg"].map(img));
    await processAll(page, 1);
    await page.getByTestId("reset").click();
    await expect(page.getByTestId("results")).toHaveCount(0);
    await expect(page.getByTestId("load-summary")).toHaveCount(0);
    await expect(page.getByTestId("model-status")).toContainText("Modelo listo");
  });
});

test.describe("decisión frente a los fixtures de Python", () => {
  test.skip(!hasFixtures, "Faltan los fixtures locales (training/scripts/make_parity_fixtures.py)");

  test("la decisión de imágenes de los fixtures coincide con fixtures.json en los dos modos", async ({ page }) => {
    const fx = loadFixtures();
    const T: number = fx.model.temperature;
    // Una sospechosa en los dos modos, una solo en alta sensibilidad (si existe) y una sin sospecha.
    const mel = 4;
    const pm = (it: any) => it.probs_calibrated[mel];
    const picks = [
      fx.items.find((it: any) => pm(it) >= 0.2),
      fx.items.find((it: any) => pm(it) >= 0.11 && pm(it) < 0.2),
      fx.items.find((it: any) => pm(it) < 0.05),
    ].filter(Boolean);
    await openApp(page);
    await page
      .getByTestId("input-multi")
      .setInputFiles(picks.map((it: any) => asBuffer(`${it.image_id}.jpg`, readFileSync(join(FIXTURES, it.file)), "image/jpeg")));
    await processAll(page, picks.length);
    for (const mode of ["alta_sensibilidad", "equilibrado"] as const) {
      await page.getByTestId(`mode-${mode}`).check();
      const ui = await rows(page);
      for (const it of picks as any[]) {
        const r = ui.find((x) => x.name === `${it.image_id}.jpg`)!;
        expect(r.suspect, `${it.image_id} ${mode}`).toBe(it.decisions[mode].mel_suspected);
        expect(r.pMel).toBeCloseTo(pm(it), 4);
        // Coherencia con la regla de decisión en TypeScript.
        expect(decide(calibrate(it.probs_raw, T), fx.model.thresholds[mode], mel) === mel).toBe(it.decisions[mode].mel_suspected);
        // La columna «Clasificación» es la clase de la regla del modo (la de las métricas de la tesis).
        expect(r.cls, `${it.image_id} ${mode}`).toBe(it.decisions[mode].pred_code);
      }
    }
  });

  test("Clasificación sigue la regla del modo: p_mel entre 0.11 y 0.20", async ({ page }) => {
    const fx = loadFixtures();
    const manifest = JSON.parse(readFileSync(join(FIXTURES, "..", "..", "public", "models", "model_manifest.json"), "utf8"));
    const name = (code: string) => manifest.classes.find((c: { code: string }) => c.code === code).name_es as string;
    const it = fx.items.find((x: any) => x.probs_calibrated[4] >= 0.11 && x.probs_calibrated[4] < 0.2);
    test.skip(!it, "Ningún fixture con p_mel entre 0.11 y 0.20");
    const other = it.decisions.equilibrado.pred_code as string;
    expect(other).not.toBe("mel");
    expect(it.decisions.alta_sensibilidad.pred_code).toBe("mel");

    await openApp(page);
    await page.getByTestId("input-single").setInputFiles(asBuffer(`${it.image_id}.jpg`, readFileSync(join(FIXTURES, it.file)), "image/jpeg"));
    await processAll(page, 1);
    const cell = page.getByTestId("cell-clasificacion");

    await expect(page.getByTestId("mode-alta_sensibilidad")).toBeChecked();
    await expect(cell).toHaveText("Melanoma");
    expect((await rows(page))[0].suspect).toBe(true);

    await page.getByTestId("mode-equilibrado").check();
    await expect(cell).toHaveText(name(other));
    expect((await rows(page))[0].suspect).toBe(false);

    // El detalle muestra la clasificación del modo y, aparte, la clase con mayor probabilidad.
    await page.getByRole("button", { name: new RegExp(`Ver detalle de ${it.image_id}`) }).click();
    await expect(page.getByTestId("detail-clasificacion")).toHaveText(name(other));
    const topCode = manifest.classes[it.probs_calibrated.indexOf(Math.max(...it.probs_calibrated))].code;
    await expect(page.getByTestId("detail-top")).toContainText(name(topCode));
    await page.keyboard.press("Escape");

    await page.getByTestId("mode-alta_sensibilidad").check();
    await expect(cell).toHaveText("Melanoma");
  });
});

