// Exportación de resultados a CSV y JSON. Funciones puras (sin DOM salvo `download`).
import type { ModelManifest, Mode } from "./manifest";
import { argmax, decisionFor } from "./postprocess";

export interface ExportItem {
  name: string;
  relativePath: string;
  probsRaw: number[];
  pCal: number[];
  lowConfidence: boolean;
}

export interface ExportContext {
  manifest: ModelManifest;
  mode: Mode;
  date: Date;
}

export const MODE_LABEL: Record<Mode, string> = {
  alta_sensibilidad: "Alta sensibilidad (cribado)",
  equilibrado: "Equilibrado",
};

export function exportRows(items: ExportItem[], ctx: ExportContext) {
  const { manifest, mode } = ctx;
  const t = manifest.thresholds[mode];
  const codes = manifest.classes.map((c) => c.code);
  return items.map((it) => {
    const d = decisionFor(it.pCal, t, manifest.mel_index);
    const top = argmax(it.pCal);
    return {
      archivo: it.name,
      ruta: it.relativePath,
      modo: mode,
      umbral: t,
      sospecha_melanoma: d.melSuspected,
      // Clase según la regla del modo (la de las métricas de la tesis para cada modo).
      clasificacion_regla: codes[d.predIndex],
      clasificacion_regla_nombre: manifest.classes[d.predIndex].name_es,
      clase_mayor_probabilidad: codes[top],
      clase_mayor_probabilidad_nombre: manifest.classes[top].name_es,
      probabilidades_calibradas: Object.fromEntries(codes.map((c, i) => [c, it.pCal[i]])),
      probabilidades_crudas: Object.fromEntries(codes.map((c, i) => [c, it.probsRaw[i]])),
      baja_confianza: it.lowConfidence,
    };
  });
}

export function toJson(items: ExportItem[], ctx: ExportContext): string {
  const { manifest, mode, date } = ctx;
  return JSON.stringify(
    {
      generado: date.toISOString(),
      modelo: { nombre: manifest.name, version: manifest.version, sha256: manifest.sha256, temperatura: manifest.temperature },
      modo: mode,
      modo_nombre: MODE_LABEL[mode],
      umbral: manifest.thresholds[mode],
      regla_decision: manifest.decision_rule,
      aviso: "Herramienta de apoyo con fines de investigación. No reemplaza el diagnóstico de un dermatólogo.",
      resultados: exportRows(items, ctx),
    },
    null,
    2,
  );
}

/** Campo CSV según RFC 4180: comillas si hay coma, comillas, salto de línea o espacios al borde. */
export function csvField(v: unknown): string {
  const s = v === null || v === undefined ? "" : String(v);
  return /[",\r\n]|^\s|\s$/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

/** Evita la inyección de fórmulas al abrir el CSV en una hoja de cálculo. */
export function safeText(s: string): string {
  return /^[=+\-@\t\r]/.test(s) ? `'${s}` : s;
}

export function toCsv(items: ExportItem[], ctx: ExportContext): string {
  const { manifest, date } = ctx;
  const codes = manifest.classes.map((c) => c.code);
  const header = [
    "archivo",
    "ruta",
    "modo",
    "umbral",
    "sospecha_melanoma",
    "clasificacion_regla",
    "clasificacion_regla_nombre",
    "clase_mayor_probabilidad",
    "clase_mayor_probabilidad_nombre",
    ...codes.map((c) => `p_cal_${c}`),
    ...codes.map((c) => `p_cruda_${c}`),
    "baja_confianza",
    "modelo",
    "version_modelo",
    "fecha",
  ];
  const lines = [header.join(",")];
  for (const r of exportRows(items, ctx)) {
    lines.push(
      [
        safeText(r.archivo),
        safeText(r.ruta),
        r.modo,
        r.umbral,
        r.sospecha_melanoma ? "si" : "no",
        r.clasificacion_regla,
        r.clasificacion_regla_nombre,
        r.clase_mayor_probabilidad,
        r.clase_mayor_probabilidad_nombre,
        ...codes.map((c) => r.probabilidades_calibradas[c].toFixed(6)),
        ...codes.map((c) => r.probabilidades_crudas[c].toFixed(6)),
        r.baja_confianza ? "si" : "no",
        manifest.name,
        manifest.version,
        date.toISOString(),
      ]
        .map(csvField)
        .join(","),
    );
  }
  // BOM para que las hojas de cálculo reconozcan UTF-8 (tildes).
  return "﻿" + lines.join("\r\n") + "\r\n";
}

export function download(content: string, filename: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function exportFileName(date: Date, ext: string): string {
  const p = (n: number) => String(n).padStart(2, "0");
  return `resultados_melanoma_${date.getFullYear()}${p(date.getMonth() + 1)}${p(date.getDate())}_${p(date.getHours())}${p(date.getMinutes())}.${ext}`;
}
