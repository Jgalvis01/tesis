// `vercel.json` debe declarar las mismas cabeceras que `security-headers.ts` (fuente de `vite preview`).
// Vercel aplica todas las reglas cuyo `source` coincide; si dos fijan la misma cabecera, gana la última.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { SECURITY_HEADERS, WORKER_CSP, WORKER_HEADERS, WORKER_PATH } from "./security-headers";

interface Rule {
  source: string;
  headers: { key: string; value: string }[];
}
const vercel = JSON.parse(readFileSync(new URL("./vercel.json", import.meta.url), "utf8")) as { headers: Rule[] };

/** `source` de Vercel (path-to-regexp) → RegExp: `(.*)` es comodín y el resto es literal. */
function toRegExp(source: string): RegExp {
  const parts = source.split("(.*)").map((p) => p.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  return new RegExp(`^${parts.join("(.*)")}$`);
}

function headersFor(path: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const r of vercel.headers) if (toRegExp(r.source).test(path)) for (const h of r.headers) out[h.key] = h.value;
  return out;
}

const pick = (h: Record<string, string>, keys: string[]) => Object.fromEntries(keys.map((k) => [k, h[k]]));
const SEC_KEYS = Object.keys(SECURITY_HEADERS);
const WORKER = "/assets/inference.worker-D5Les4tR.js";

describe("vercel.json", () => {
  it.each(["/", "/index.html", "/assets/index-BPBvwWzk.js", "/vendor/opencv/5.0.0/opencv.js", "/models/model_manifest.json"])(
    "%s lleva la CSP estricta de §5.4 y el resto de cabeceras de seguridad",
    (path) => {
      const h = headersFor(path);
      expect(pick(h, SEC_KEYS)).toEqual(SECURITY_HEADERS);
      expect(h["Content-Security-Policy"]).not.toContain("'unsafe-eval'");
    },
  );

  it("el worker recibe su CSP propia con 'unsafe-eval' y las demás cabeceras iguales", () => {
    expect(WORKER_PATH.test(WORKER)).toBe(true);
    const h = headersFor(WORKER);
    expect(pick(h, SEC_KEYS)).toEqual(WORKER_HEADERS);
    expect(h["Content-Security-Policy"]).toBe(WORKER_CSP);
    expect(h["Content-Security-Policy"]).toContain("'unsafe-eval'");
  });

  it("la regla del worker va después de la regla global", () => {
    const iGlobal = vercel.headers.findIndex((r) => r.source === "/(.*)");
    const iWorker = vercel.headers.findIndex((r) => toRegExp(r.source).test(WORKER) && r.headers.some((x) => x.key === "Content-Security-Policy") && r.source !== "/(.*)");
    expect(iGlobal).toBeGreaterThanOrEqual(0);
    expect(iWorker).toBeGreaterThan(iGlobal);
  });

  it("solo el worker recibe 'unsafe-eval'", () => {
    for (const p of ["/assets/index-x.js", "/assets/inference.worker-x.js.map", "/vendor/ort/1.31.1/ort.wasm.min.mjs"]) {
      expect(headersFor(p)["Content-Security-Policy"]).not.toContain("'unsafe-eval'");
    }
  });

  it("tipos MIME y caché", () => {
    expect(headersFor("/vendor/ort/1.31.1/ort-wasm-simd-threaded.wasm")["Content-Type"]).toBe("application/wasm");
    expect(headersFor("/models/mobilenetv3_seed44_384.onnx")["Content-Type"]).toBe("application/octet-stream");
    expect(headersFor("/models/mobilenetv3_seed44_384.onnx")["Cache-Control"]).toContain("immutable");
    expect(headersFor("/vendor/opencv/5.0.0/opencv.js")["Cache-Control"]).toContain("immutable");
    expect(headersFor("/models/model_manifest.json")["Cache-Control"]).toBe("no-cache");
    expect(headersFor("/")["Cache-Control"]).toBeUndefined();
  });

  it("sin analítica ni recursos de terceros en la CSP", () => {
    const csp = SECURITY_HEADERS["Content-Security-Policy"];
    expect(csp).not.toMatch(/https?:/);
    expect(WORKER_CSP).not.toMatch(/https?:/);
  });
});
