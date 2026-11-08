import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { csvField, exportFileName, safeText, toCsv, toJson, type ExportItem } from "./exporters";
import type { ModelManifest } from "./manifest";

const manifest = JSON.parse(readFileSync(new URL("../../public/models/model_manifest.json", import.meta.url), "utf8")) as ModelManifest;
const date = new Date("2026-11-08T12:00:00Z");

const item = (pMel: number, name = "a.jpg"): ExportItem => {
  const rest = (1 - pMel) / 6;
  const pCal = [rest, rest, rest, rest, pMel, rest, rest];
  return { name, relativePath: `lote/${name}`, probsRaw: pCal, pCal, lowConfidence: false };
};

describe("toCsv", () => {
  it("cabecera, BOM, una fila por imagen y decisión según el modo", () => {
    const csv = toCsv([item(0.15), item(0.05, "b.jpg")], { manifest, mode: "alta_sensibilidad", date });
    expect(csv.startsWith("﻿")).toBe(true);
    const lines = csv.slice(1).trim().split("\r\n");
    expect(lines).toHaveLength(3);
    const h = lines[0].split(",");
    expect(h.slice(0, 9)).toEqual([
      "archivo",
      "ruta",
      "modo",
      "umbral",
      "sospecha_melanoma",
      "clasificacion_regla",
      "clasificacion_regla_nombre",
      "clase_mayor_probabilidad",
      "clase_mayor_probabilidad_nombre",
    ]);
    expect(h).toContain("p_cal_mel");
    expect(h).toContain("version_modelo");
    const r1 = lines[1].split(",");
    expect(r1[3]).toBe("0.11");
    expect(r1[4]).toBe("si");
    expect(r1[5]).toBe("mel");
    expect(lines[2].split(",")[4]).toBe("no");
  });

  it("clasificación por la regla frente a clase con mayor probabilidad", () => {
    // p_mel = 0.15 y nv = 0.6: con t = 0.11 la regla da mel aunque la clase más probable sea nv.
    const pCal = [0.05, 0.05, 0.1, 0.02, 0.15, 0.6, 0.03];
    const it: ExportItem = { name: "x.jpg", relativePath: "x.jpg", probsRaw: pCal, pCal, lowConfidence: false };
    const row = (mode: "alta_sensibilidad" | "equilibrado") =>
      toCsv([it], { manifest, mode, date }).slice(1).trim().split(/\r\n/)[1].split(",");
    expect(row("alta_sensibilidad").slice(5, 9)).toEqual(["mel", "Melanoma", "nv", "Nevo melanocítico"]);
    expect(row("equilibrado").slice(5, 9)).toEqual(["nv", "Nevo melanocítico", "nv", "Nevo melanocítico"]);
  });

  it("el mismo resultado cambia con el modo equilibrado (t = 0.20)", () => {
    const csv = toCsv([item(0.15)], { manifest, mode: "equilibrado", date });
    const r = csv.slice(1).trim().split("\r\n")[1].split(",");
    expect(r[3]).toBe("0.2");
    expect(r[4]).toBe("no");
  });
});

describe("toJson", () => {
  it("incluye modelo, modo, umbral y probabilidades por clase", () => {
    const j = JSON.parse(toJson([item(0.3)], { manifest, mode: "equilibrado", date }));
    expect(j.modelo.sha256).toBe(manifest.sha256);
    expect(j.umbral).toBe(0.2);
    expect(j.resultados[0].sospecha_melanoma).toBe(true);
    expect(j.resultados[0].clasificacion_regla).toBe("mel");
    expect(j.resultados[0].clase_mayor_probabilidad).toBe("mel");
    expect(Object.keys(j.resultados[0].probabilidades_calibradas)).toEqual(["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]);
  });
});

describe("utilidades", () => {
  it("csvField escapa comas, comillas y saltos de línea", () => {
    expect(csvField("a,b")).toBe('"a,b"');
    expect(csvField('di "hola"')).toBe('"di ""hola"""');
    expect(csvField("x\ny")).toBe('"x\ny"');
    expect(csvField("simple")).toBe("simple");
  });
  it("safeText neutraliza fórmulas", () => {
    expect(safeText("=HYPERLINK(1)")).toBe("'=HYPERLINK(1)");
    expect(safeText("normal.jpg")).toBe("normal.jpg");
  });
  it("nombre de archivo con fecha", () => {
    expect(exportFileName(new Date(2026, 10, 8, 9, 5), "csv")).toBe("resultados_melanoma_20261108_0905.csv");
  });
});
