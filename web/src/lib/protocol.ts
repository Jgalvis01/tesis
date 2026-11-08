// Mensajes entre la interfaz y el worker de inferencia.
import type { ModelInfo } from "./model";
import type { RgbImage, StageName } from "./preprocess";

export interface WorkItem {
  id: string;
  file: Blob;
}

export type WorkerRequest =
  | { type: "init" }
  | { type: "process"; jobId: number; items: WorkItem[] }
  | { type: "cancel"; jobId: number }
  | { type: "preview"; reqId: number; file: Blob }
  // Solo para la paridad JS ↔ Python (tests/parity):
  | { type: "debug-stages"; reqId: number; file: Blob }
  | { type: "debug-stage"; reqId: number; stage: Exclude<StageName, "decoded">; input: RgbImage }
  | { type: "debug-run"; reqId: number; input: RgbImage };

export interface ReadyInfo extends ModelInfo {
  opencvVersion: string;
  ortVersion: string;
  opencvMs: number;
}

export type WorkerResponse =
  | { type: "ready"; info: ReadyInfo }
  | { type: "init-error"; message: string }
  | { type: "progress"; jobId: number; done: number; total: number }
  | { type: "result"; jobId: number; id: string; probs: number[]; ms: number }
  | { type: "item-error"; jobId: number; id: string; reason: "decode" | "other"; message: string }
  | { type: "job-done"; jobId: number; cancelled: boolean }
  | { type: "preview-result"; reqId: number; blob?: Blob; error?: string }
  | {
      type: "debug-result";
      reqId: number;
      error?: string;
      stages?: Partial<Record<StageName, RgbImage>>;
      image?: RgbImage;
      probs?: number[];
      ms?: number;
    };
