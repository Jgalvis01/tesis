// Carga del ONNX con onnxruntime-web (WASM), verificación del SHA-256 del manifiesto e inferencia.
// `ort` es el build ESM de onnxruntime-web cargado con import() en el worker (ver inference.worker.ts).

import type * as Ort from "onnxruntime-web";
import { modelUrl, type ModelManifest } from "./manifest";

export type OrtModule = typeof Ort;

export interface ModelInfo {
  backend: "wasm";
  threads: number;
  crossOriginIsolated: boolean;
  loadMs: number;
  warmupMs: number;
}

export async function sha256Hex(buf: ArrayBuffer): Promise<string> {
  const d = await crypto.subtle.digest("SHA-256", buf);
  return Array.from(new Uint8Array(d), (b) => b.toString(16).padStart(2, "0")).join("");
}

export function threadCount(isolated: boolean, cores: number | undefined): number {
  // Hilos solo con aislamiento de origen (SharedArrayBuffer); si no, 1.
  if (!isolated) return 1;
  return Math.max(1, Math.min(4, cores ?? 1));
}

export class Model {
  private constructor(
    private readonly ort: OrtModule,
    private readonly session: Ort.InferenceSession,
    readonly manifest: ModelManifest,
    readonly info: ModelInfo,
  ) {}

  static async load(ort: OrtModule, manifest: ModelManifest, wasmBase: string): Promise<Model> {
    const t0 = performance.now();
    const isolated = Boolean((globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated);
    ort.env.wasm.wasmPaths = wasmBase;
    ort.env.wasm.numThreads = threadCount(isolated, globalThis.navigator?.hardwareConcurrency);
    ort.env.wasm.proxy = false; // ya estamos en un worker
    ort.env.logLevel = "warning";

    const r = await fetch(modelUrl(manifest));
    if (!r.ok) throw new Error(`No se pudo descargar el modelo (${r.status}).`);
    const buf = await r.arrayBuffer();
    const sha = await sha256Hex(buf);
    if (sha !== manifest.sha256) {
      throw new Error(`El SHA-256 del modelo no coincide con el manifiesto (${sha.slice(0, 12)}…).`);
    }
    const session = await ort.InferenceSession.create(new Uint8Array(buf), {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    const loadMs = performance.now() - t0;
    const model = new Model(ort, session, manifest, {
      backend: "wasm",
      threads: ort.env.wasm.numThreads ?? 1,
      crossOriginIsolated: isolated,
      loadMs,
      warmupMs: 0,
    });
    const t1 = performance.now();
    const size = manifest.input.shape[1] as number;
    await model.run(new Float32Array(size * size * 3)); // calentamiento
    model.info.warmupMs = performance.now() - t1;
    return model;
  }

  /** Una imagen NHWC float32 [384·384·3] → probabilidades softmax (7). */
  async run(input: Float32Array): Promise<number[]> {
    const size = this.manifest.input.shape[1] as number;
    const tensor = new this.ort.Tensor("float32", input, [1, size, size, 3]);
    try {
      const out = await this.session.run({ [this.manifest.onnx.input_name]: tensor });
      const t = out[this.manifest.onnx.output_name] ?? Object.values(out)[0];
      try {
        return Array.from(t.data as Float32Array);
      } finally {
        t.dispose();
      }
    } finally {
      tensor.dispose();
    }
  }
}
