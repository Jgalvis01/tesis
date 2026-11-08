// Copia a public/vendor/ los recursos que se sirven desde el propio sitio (sin CDN, Adenda v8.0 §0 regla 4):
//   - onnxruntime-web: build ESM para el worker de módulo + runtime WASM (SIMD, con hilos)
//   - OpenCV.js 5.0.0 (WASM embebido)
// Las rutas llevan la versión para poder servirlas con caché larga `immutable`.
import { copyFileSync, mkdirSync, readFileSync, existsSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const nm = join(root, "node_modules");
const version = (pkg) => JSON.parse(readFileSync(join(nm, pkg, "package.json"), "utf8")).version;

const ortVersion = version("onnxruntime-web");
const cvVersion = version("@techstark/opencv-js").split("-")[0]; // 5.0.0-release.1 → 5.0.0

const copies = [
  ["onnxruntime-web/dist/ort.wasm.min.mjs", `ort/${ortVersion}/ort.wasm.min.mjs`],
  ["onnxruntime-web/dist/ort-wasm-simd-threaded.mjs", `ort/${ortVersion}/ort-wasm-simd-threaded.mjs`],
  ["onnxruntime-web/dist/ort-wasm-simd-threaded.wasm", `ort/${ortVersion}/ort-wasm-simd-threaded.wasm`],
  ["@techstark/opencv-js/dist/opencv.js", `opencv/${cvVersion}/opencv.js`],
];

const vendor = join(root, "public", "vendor");
if (!existsSync(join(nm, "onnxruntime-web"))) {
  console.log("copy-vendor: node_modules incompleto, se omite");
  process.exit(0);
}
rmSync(vendor, { recursive: true, force: true });
for (const [src, dst] of copies) {
  const to = join(vendor, dst);
  mkdirSync(dirname(to), { recursive: true });
  copyFileSync(join(nm, src), to);
}
const info = { ort: { version: ortVersion, base: `/vendor/ort/${ortVersion}/` }, opencv: { version: cvVersion, url: `/vendor/opencv/${cvVersion}/opencv.js` } };
writeFileSync(join(root, "src", "lib", "vendor.json"), JSON.stringify(info, null, 2) + "\n");
console.log(`copy-vendor: onnxruntime-web ${ortVersion}, OpenCV.js ${cvVersion} → public/vendor/`);
