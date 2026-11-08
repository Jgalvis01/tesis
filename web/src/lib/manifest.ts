// Tipos de `public/models/model_manifest.json` (generado por training/scripts/export_web_model.py).

export type Mode = "alta_sensibilidad" | "equilibrado";
export const MODES: readonly Mode[] = ["alta_sensibilidad", "equilibrado"] as const;

export interface ClassInfo {
  index: number;
  code: string;
  name_es: string;
}

export interface ModeTestMetrics {
  threshold: number | null;
  decision: string;
  accuracy: number;
  balanced_accuracy: number;
  macro_f1: number;
  weighted_f1: number;
  mel_sensitivity: number;
  mel_specificity: number;
  mel_precision: number;
  mel_auc: number;
  macro_auc_ovr: number;
  ci95: Record<string, [number, number]>;
}

export interface ModelManifest {
  name: string;
  version: string;
  created_at: string;
  origin: {
    arch: string;
    seed: number;
    recipe: string;
    run: string;
    checkpoint: string;
    checkpoint_sha256: string;
    tag: string;
    tag_commit: string | null;
    export_commit: string | null;
    preregistro: string;
    export_via: string;
    precision: string;
  };
  file: string;
  sha256: string;
  size_bytes: number;
  onnx: { opset: number; input_name: string; output_name: string };
  input: { shape: (string | number)[]; layout: string; dtype: string; range: [number, number]; channel_order: string };
  output: { shape: (string | number)[]; type: string };
  classes: ClassInfo[];
  mel_index: number;
  temperature: number;
  calibration: string;
  decision_rule: string;
  thresholds: Record<Mode, number>;
  default_mode: Mode;
  low_confidence_below: number;
  preprocessing: {
    opencv_version: string;
    stages: Array<Record<string, unknown> & { name: string }>;
    [k: string]: unknown;
  };
  test_metrics: {
    source: string;
    n_test: number;
    bootstrap: { n_boot: number; seed: number; method: string };
    argmax: ModeTestMetrics;
    equilibrado: ModeTestMetrics;
    alta_sensibilidad: ModeTestMetrics;
  };
}

export const MODELS_BASE = "/models/";
export const MANIFEST_URL = `${MODELS_BASE}model_manifest.json`;

export async function fetchManifest(url = MANIFEST_URL): Promise<ModelManifest> {
  const r = await fetch(url, { cache: "no-cache" });
  if (!r.ok) throw new Error(`No se pudo cargar el manifiesto del modelo (${r.status}).`);
  return (await r.json()) as ModelManifest;
}

/** URL del modelo con el SHA-256 en la consulta: cambia si cambia el modelo (caché `immutable`). */
export function modelUrl(m: ModelManifest): string {
  return `${MODELS_BASE}${m.file}?sha256=${m.sha256.slice(0, 16)}`;
}
