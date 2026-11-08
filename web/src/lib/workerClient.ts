// Cliente del worker de inferencia para la interfaz y las pruebas de paridad.
import type { ReadyInfo, WorkerRequest, WorkerResponse, WorkItem } from "./protocol";

type DebugResult = Extract<WorkerResponse, { type: "debug-result" }>;

export interface JobHandlers {
  onProgress?(done: number, total: number): void;
  onResult?(id: string, probs: number[], ms: number): void;
  onItemError?(id: string, reason: "decode" | "other", message: string): void;
}

export class InferenceClient {
  private worker: Worker;
  private ready: Promise<ReadyInfo>;
  private nextId = 1;
  private pending = new Map<number, (r: WorkerResponse) => void>();
  private jobs = new Map<number, { handlers: JobHandlers; resolve: (cancelled: boolean) => void }>();

  constructor() {
    this.worker = new Worker(new URL("./inference.worker.ts", import.meta.url), { name: "inferencia", type: "module" });
    this.ready = new Promise((resolve, reject) => {
      const onMsg = (ev: MessageEvent<WorkerResponse>) => {
        if (ev.data.type === "ready") resolve(ev.data.info);
        else if (ev.data.type === "init-error") reject(new Error(ev.data.message));
        else return;
        this.worker.removeEventListener("message", onMsg);
      };
      this.worker.addEventListener("message", onMsg);
      this.worker.addEventListener("error", (e) => reject(new Error(e.message || "Error en el worker de inferencia.")));
    });
    this.worker.addEventListener("message", (ev: MessageEvent<WorkerResponse>) => this.dispatch(ev.data));
    this.send({ type: "init" });
  }

  whenReady(): Promise<ReadyInfo> {
    return this.ready;
  }

  private send(msg: WorkerRequest) {
    this.worker.postMessage(msg);
  }

  private dispatch(m: WorkerResponse) {
    switch (m.type) {
      case "progress":
        this.jobs.get(m.jobId)?.handlers.onProgress?.(m.done, m.total);
        break;
      case "result":
        this.jobs.get(m.jobId)?.handlers.onResult?.(m.id, m.probs, m.ms);
        break;
      case "item-error":
        this.jobs.get(m.jobId)?.handlers.onItemError?.(m.id, m.reason, m.message);
        break;
      case "job-done": {
        const j = this.jobs.get(m.jobId);
        this.jobs.delete(m.jobId);
        j?.resolve(m.cancelled);
        break;
      }
      case "preview-result":
      case "debug-result": {
        const cb = this.pending.get(m.reqId);
        this.pending.delete(m.reqId);
        cb?.(m);
        break;
      }
    }
  }

  /** Procesa las imágenes una a una. Devuelve `true` si se canceló. */
  process(items: WorkItem[], handlers: JobHandlers): { jobId: number; done: Promise<boolean> } {
    const jobId = this.nextId++;
    const done = new Promise<boolean>((resolve) => this.jobs.set(jobId, { handlers, resolve }));
    this.send({ type: "process", jobId, items });
    return { jobId, done };
  }

  cancel(jobId: number) {
    this.send({ type: "cancel", jobId });
  }

  private request<T extends WorkerResponse>(build: (reqId: number) => WorkerRequest): Promise<T> {
    const reqId = this.nextId++;
    return new Promise<T>((resolve) => {
      this.pending.set(reqId, (r) => resolve(r as T));
      this.send(build(reqId));
    });
  }

  async preview(file: Blob): Promise<Blob> {
    const r = await this.request<Extract<WorkerResponse, { type: "preview-result" }>>((reqId) => ({ type: "preview", reqId, file }));
    if (!r.blob) throw new Error(r.error ?? "No se pudo generar la vista preprocesada.");
    return r.blob;
  }

  debugStages(file: Blob): Promise<DebugResult> {
    return this.request<DebugResult>((reqId) => ({ type: "debug-stages", reqId, file }));
  }

  debugStage(stage: "resize" | "median" | "hair" | "clahe", input: { width: number; height: number; data: Uint8Array }): Promise<DebugResult> {
    return this.request<DebugResult>((reqId) => ({ type: "debug-stage", reqId, stage, input }));
  }

  debugRun(input: { width: number; height: number; data: Uint8Array }): Promise<DebugResult> {
    return this.request<DebugResult>((reqId) => ({ type: "debug-run", reqId, input }));
  }

  terminate() {
    this.worker.terminate();
  }
}
