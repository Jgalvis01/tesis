// Une los resultados parciales de tests/perf.spec.ts (test-results/perf/) en docs/resultados/app_web_rendimiento.md.
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const dir = join(root, "test-results", "perf");
const parts = ["perf_chromium.md", "perf_firefox.md", "memory_chromium.md"].map((f) => join(dir, f));
const missing = parts.filter((p) => !existsSync(p));
if (missing.length) {
  console.error(`merge-perf-report: faltan ${missing.join(", ")}`);
  process.exit(1);
}
const out = [
  "# Rendimiento y memoria de la app web (Adenda v8.0 §5.3 y §6)",
  "",
  `Generado: ${new Date().toISOString()} · build de producción en \`vite preview\` con las cabeceras de §5.4 · imágenes crudas de HAM10000 de **train** (JPEG 600×450).`,
  "",
  ...parts.map((p) => readFileSync(p, "utf8").trim() + "\n"),
].join("\n");
const target = join(root, "..", "docs", "resultados", "app_web_rendimiento.md");
writeFileSync(target, out + "\n", "utf8");
console.log(`merge-perf-report: ${target}`);
