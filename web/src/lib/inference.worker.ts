// Worker de inferencia: decodificación, preprocesamiento (OpenCV.js) e inferencia (onnxruntime-web), una imagen
// a la vez, con progreso y cancelación, sin bloquear la interfaz.
//
// Es un worker de **módulo ES** (Vite lo sirve así en desarrollo y `worker.format: "es"` en el build). Los
// recursos se cargan con import() dinámico desde /vendor/ (mismo origen, sin CDN):
//   - OpenCV.js 5.0.0 es UMD: importado como módulo, sin `module` ni `window`, se registra en `globalThis.cv`
//     como una Promise que se resuelve con el módulo inicializado.
//   - onnxruntime-web se carga con su build ESM `ort.wasm.min.mjs`.

import { decodeToRgba, DecodeError, rgbToPngBlob } from "./decode";
import { fetchManifest, type ModelManifest } from "./manifest";
import { Model, type OrtModule } from "./model";
import { applyStage, checkManifestSpec, preprocessRgba, toModelInput, type CV } from "./preprocess";
import type { WorkerRequest, WorkerResponse } from "./protocol";
import vendor from "./vendor.json";

const scope = globalThis as unknown as {
  cv?: Promise<CV> | CV;
  postMessage(msg: WorkerResponse, transfer?: Transferable[]): void;
  onmessage: ((ev: MessageEvent<WorkerRequest>) => void) | null;
};

let cv: CV | null = null;
let model: Model | null = null;
let manifest: ModelManifest | null = null;
let initPromise: Promise<void> | null = null;
const cancelled = new Set<number>();
let queue: Promise<void> = Promise.resolve();

/** URL absoluta: en desarrollo Vite reescribe los import() de rutas que empiezan por "/" y no sirve así public/. */
function absolute(path: string): string {
  return new URL(path, globalThis.location.origin).href;
}

function post(msg: WorkerResponse, transfer: Transferable[] = []) {
  scope.postMessage(msg, transfer);
}

async function init(): Promise<void> {
  const t0 = performance.now();
  manifest = await fetchManifest();
  const problems = checkManifestSpec(manifest.preprocessing.stages);
  if (problems.length) throw new Error(`El manifiesto no coincide con el preprocesamiento implementado: ${problems.join(", ")}`);

  await import(/* @vite-ignore */ absolute(vendor.opencv.url));
  // No usar `await scope.cv` directamente con un módulo ya resuelto: algunos builds de Emscripten exponen `then`.
  const maybe = scope.cv;
  cv = maybe && typeof (maybe as Promise<CV>).then === "function" && !(maybe as CV).Mat ? await (maybe as Promise<CV>) : maybe;
  if (!cv || typeof cv.inpaint !== "function" || typeof cv.CLAHE !== "function") {
    throw new Error("OpenCV.js no expone inpaint o CLAHE.");
  }
  const opencvMs = performance.now() - t0;

  const ort = (await import(/* @vite-ignore */ absolute(`${vendor.ort.base}ort.wasm.min.mjs`))) as OrtModule;
  if (!ort?.InferenceSession) throw new Error("No se pudo cargar onnxruntime-web.");
  model = await Model.load(ort, manifest, vendor.ort.base);
  post({
    type: "ready",
    info: { ...model.info, opencvVersion: vendor.opencv.version, ortVersion: vendor.ort.version, opencvMs },
  });
}

async function processOne(file: Blob) {
  const t0 = performance.now();
  const rgba = await decodeToRgba(file);
  const { image } = preprocessRgba(cv, rgba, false);
  const probs = await model!.run(toModelInput(image));
  return { probs, ms: performance.now() - t0 };
}

async function runJob(jobId: number, items: { id: string; file: Blob }[]) {
  let done = 0;
  post({ type: "progress", jobId, done, total: items.length });
  for (const it of items) {
    if (cancelled.has(jobId)) break;
    try {
      const { probs, ms } = await processOne(it.file);
      post({ type: "result", jobId, id: it.id, probs, ms });
    } catch (e) {
      post({
        type: "item-error",
        jobId,
        id: it.id,
        reason: e instanceof DecodeError ? "decode" : "other",
        message: e instanceof Error ? e.message : String(e),
      });
    }
    done++;
    post({ type: "progress", jobId, done, total: items.length });
    // Cede el turno para que llegue un posible mensaje de cancelación.
    await new Promise((r) => setTimeout(r, 0));
  }
  const wasCancelled = cancelled.has(jobId);
  cancelled.delete(jobId);
  post({ type: "job-done", jobId, cancelled: wasCancelled });
}

function ensureInit(): Promise<void> {
  initPromise ??= init().catch((e) => {
    initPromise = null;
    post({ type: "init-error", message: e instanceof Error ? e.message : String(e) });
    throw e;
  });
  return initPromise;
}

scope.onmessage = (ev: MessageEvent<WorkerRequest>) => {
  const msg = ev.data;
  if (msg.type === "init") {
    ensureInit().catch(() => {});
    return;
  }
  if (msg.type === "cancel") {
    cancelled.add(msg.jobId);
    return;
  }
  // El resto se serializa: una imagen a la vez.
  queue = queue
    .then(() => ensureInit())
    .then(async () => {
      switch (msg.type) {
        case "process":
          await runJob(msg.jobId, msg.items);
          break;
        case "preview":
          try {
            const { image } = preprocessRgba(cv, await decodeToRgba(msg.file), false);
            post({ type: "preview-result", reqId: msg.reqId, blob: await rgbToPngBlob(image) });
          } catch (e) {
            post({ type: "preview-result", reqId: msg.reqId, error: e instanceof Error ? e.message : String(e) });
          }
          break;
        case "debug-stages":
          try {
            const t0 = performance.now();
            const r = preprocessRgba(cv, await decodeToRgba(msg.file), true);
            const probs = await model!.run(toModelInput(r.image));
            post({ type: "debug-result", reqId: msg.reqId, stages: r.stages, probs, ms: performance.now() - t0 });
          } catch (e) {
            post({ type: "debug-result", reqId: msg.reqId, error: e instanceof Error ? e.message : String(e) });
          }
          break;
        case "debug-stage":
          try {
            post({ type: "debug-result", reqId: msg.reqId, image: applyStage(cv, msg.stage, msg.input) });
          } catch (e) {
            post({ type: "debug-result", reqId: msg.reqId, error: e instanceof Error ? e.message : String(e) });
          }
          break;
        case "debug-run":
          try {
            post({ type: "debug-result", reqId: msg.reqId, probs: await model!.run(toModelInput(msg.input)) });
          } catch (e) {
            post({ type: "debug-result", reqId: msg.reqId, error: e instanceof Error ? e.message : String(e) });
          }
          break;
      }
    })
    .catch(() => {});
};
