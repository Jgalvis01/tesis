// Página de paridad JS ↔ Python (solo en desarrollo; no entra en el build).
// Usa el mismo worker de inferencia que la aplicación. Para cada fixture devuelve histogramas de |Δ| por etapa
// (acumulado y aislado) y las probabilidades del modelo, sin mover imágenes completas a Node.
import { decodeToRgba } from "../../src/lib/decode";
import type { RgbImage, StageName } from "../../src/lib/preprocess";
import { InferenceClient } from "../../src/lib/workerClient";

const FIXTURES = "/tests/fixtures";
const PIPE: Exclude<StageName, "decoded">[] = ["resize", "median", "hair", "clahe"];

export interface DiffStats {
  sizeMatch: boolean;
  /** Histograma de |Δ| por elemento (canal) en uint8: 256 casillas. */
  hist: number[];
  n: number;
  mae: number;
  p99: number;
  max: number;
  /** Fracción de píxeles (no canales) con alguna diferencia. */
  pixelsChanged: number;
}

function rgbaToRgb(img: { width: number; height: number; data: Uint8ClampedArray | Uint8Array }): RgbImage {
  const out = new Uint8Array(img.width * img.height * 3);
  for (let i = 0, j = 0; j < out.length; i += 4, j += 3) {
    out[j] = img.data[i];
    out[j + 1] = img.data[i + 1];
    out[j + 2] = img.data[i + 2];
  }
  return { width: img.width, height: img.height, data: out };
}

async function loadRgb(url: string): Promise<RgbImage> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return rgbaToRgb(await decodeToRgba(await r.blob()));
}

function percentile(hist: number[], n: number, q: number): number {
  const target = Math.ceil(q * n);
  let acc = 0;
  for (let v = 0; v < hist.length; v++) {
    acc += hist[v];
    if (acc >= target) return v;
  }
  return hist.length - 1;
}

export function diff(a: RgbImage, b: RgbImage): DiffStats {
  const hist = new Array<number>(256).fill(0);
  if (a.width !== b.width || a.height !== b.height) {
    return { sizeMatch: false, hist, n: 0, mae: NaN, p99: NaN, max: NaN, pixelsChanged: NaN };
  }
  let sum = 0;
  let max = 0;
  let changed = 0;
  for (let i = 0; i < a.data.length; i += 3) {
    let any = false;
    for (let c = 0; c < 3; c++) {
      const d = Math.abs(a.data[i + c] - b.data[i + c]);
      hist[d]++;
      sum += d;
      if (d > max) max = d;
      if (d) any = true;
    }
    if (any) changed++;
  }
  const n = a.data.length;
  return { sizeMatch: true, hist, n, mae: sum / n, p99: percentile(hist, n, 0.99), max, pixelsChanged: changed / (n / 3) };
}

const client = new InferenceClient();
const status = document.getElementById("status")!;

const ready = client.whenReady().then(
  (info) => {
    status.textContent = `Listo: ${JSON.stringify(info)}`;
    return info;
  },
  (e: Error) => {
    status.textContent = `Error: ${e.message}`;
    throw e;
  },
);

async function runFixture(id: string) {
  const base = `${FIXTURES}/${id}`;
  const original = await (await fetch(`${base}/original.jpg`)).blob();
  const py: Partial<Record<StageName, RgbImage>> = {};
  for (const s of ["decoded", ...PIPE] as StageName[]) py[s] = await loadRgb(`${base}/${s}.png`);

  // Acumulado: pipeline JS completo desde el JPEG.
  const full = await client.debugStages(original);
  if (full.error || !full.stages) throw new Error(full.error ?? "sin etapas");
  const cumulative: Record<string, DiffStats> = {};
  for (const s of ["decoded", ...PIPE] as StageName[]) cumulative[s] = diff(full.stages[s]!, py[s]!);

  // Aislado: cada etapa JS aplicada a la salida de Python de la etapa anterior.
  const isolated: Record<string, DiffStats> = {};
  let prev: StageName = "decoded";
  for (const s of PIPE) {
    const r = await client.debugStage(s, py[prev]!);
    if (r.error || !r.image) throw new Error(r.error ?? "sin imagen");
    isolated[s] = diff(r.image, py[s]!);
    prev = s;
  }

  // Control negativo: CLAHE de JS frente a la etapa anterior de Python (vello). Debe diferir; si saliera idéntico,
  // la comparación estaría mal construida (p. ej., comparando una imagen consigo misma).
  const control = diff(full.stages.clahe!, py.hair!);

  // Modelo solo: onnxruntime-web con la entrada exacta de Python.
  const modelOnly = await client.debugRun(py.clahe!);
  if (modelOnly.error || !modelOnly.probs) throw new Error(modelOnly.error ?? "sin probabilidades");

  return { id, cumulative, isolated, control, probsJs: full.probs!, probsJsOnPyInput: modelOnly.probs, ms: full.ms! };
}

(window as unknown as Record<string, unknown>).parity = { ready, runFixture };
