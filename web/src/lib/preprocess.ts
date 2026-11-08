// Réplica en OpenCV.js 5.0 del pipeline de `preprocessing/src` con `pipeline_config_384.yaml`
// (especificación en docs/app_web.md §Preprocesamiento y en `model_manifest.json`).
//
//   RGB → resize con padding negro (INTER_AREA, 384×384) → mediana 3 → vello (gris, black-hat con cruz
//   17×17, umbral 10, inpaint Telea radio 1) → CLAHE (clip 2.0, 8×8) sobre L de LAB → RGB → float32 [0, 255]
//
// Cada `cv.Mat` creado aquí se libera con `.delete()` en un bloque `finally`.

/* eslint-disable @typescript-eslint/no-explicit-any */
/** Módulo de OpenCV.js inicializado (sin tipos: se carga con importScripts en el worker). */
export type CV = any;
/** cv.Mat */
export type Mat = any;

export const SPEC = {
  size: 384,
  interpolation: "INTER_AREA",
  padValue: [0, 0, 0],
  medianKsize: 3,
  hairKernel: 17,
  hairThreshold: 10,
  inpaintRadius: 1,
  claheClip: 2.0,
  claheTiles: 8,
} as const;

export const STAGES = ["decoded", "resize", "median", "hair", "clahe"] as const;
export type StageName = (typeof STAGES)[number];

/** Imagen RGB entrelazada uint8 (fila a fila). */
export interface RgbImage {
  width: number;
  height: number;
  data: Uint8Array;
}

export interface RgbaLike {
  width: number;
  height: number;
  data: Uint8ClampedArray | Uint8Array;
}

/** Libera Mats aunque alguno sea nulo o ya se haya liberado. */
export function release(...mats: (Mat | null | undefined)[]): void {
  for (const m of mats) {
    if (m && typeof m.isDeleted === "function" && !m.isDeleted()) m.delete();
  }
}

export function rgbaToRgbMat(cv: CV, rgba: RgbaLike): Mat {
  const src = new cv.Mat(rgba.height, rgba.width, cv.CV_8UC4);
  try {
    src.data.set(rgba.data);
    const dst = new cv.Mat();
    cv.cvtColor(src, dst, cv.COLOR_RGBA2RGB);
    return dst;
  } finally {
    release(src);
  }
}

export function rgbToMat(cv: CV, img: RgbImage): Mat {
  if (img.data.length !== img.width * img.height * 3) throw new Error("Tamaño de imagen RGB inconsistente.");
  const m = new cv.Mat(img.height, img.width, cv.CV_8UC3);
  m.data.set(img.data);
  return m;
}

export function matToRgb(m: Mat): RgbImage {
  // No comparar con el código numérico de CV_8UC3: OpenCV 5 cambió la codificación de tipos.
  if (m.channels() !== 3 || m.elemSize() !== 3) throw new Error("Se esperaba una imagen de 3 canales uint8.");
  return { width: m.cols, height: m.rows, data: new Uint8Array(m.data) };
}

/** Tamaño tras escalar con el lado mayor a 384, truncado como `int()` en Python. */
export function padGeometry(w: number, h: number, size = SPEC.size) {
  const scale = Math.min(size / w, size / h);
  const newW = Math.trunc(w * scale);
  const newH = Math.trunc(h * scale);
  const top = Math.floor((size - newH) / 2);
  const left = Math.floor((size - newW) / 2);
  return { newW, newH, top, bottom: size - newH - top, left, right: size - newW - left };
}

/** resize.py, estrategia `pad`. */
export function resizePad(cv: CV, src: Mat): Mat {
  const g = padGeometry(src.cols, src.rows);
  const resized = new cv.Mat();
  const dsize = new cv.Size(g.newW, g.newH);
  try {
    cv.resize(src, resized, dsize, 0, 0, cv.INTER_AREA);
    const dst = new cv.Mat();
    cv.copyMakeBorder(resized, dst, g.top, g.bottom, g.left, g.right, cv.BORDER_CONSTANT, new cv.Scalar(0, 0, 0, 0));
    return dst;
  } finally {
    release(resized);
  }
}

/** denoise.py, filtro de mediana. */
export function median(cv: CV, src: Mat): Mat {
  const dst = new cv.Mat();
  cv.medianBlur(src, dst, SPEC.medianKsize);
  return dst;
}

/** denoise.py, eliminación de vello: black-hat sobre gris → umbral → inpainting Telea sobre RGB. */
export function removeHair(cv: CV, src: Mat): Mat {
  const gray = new cv.Mat();
  const blackhat = new cv.Mat();
  const mask = new cv.Mat();
  const kernel = cv.getStructuringElement(cv.MORPH_CROSS, new cv.Size(SPEC.hairKernel, SPEC.hairKernel));
  try {
    cv.cvtColor(src, gray, cv.COLOR_RGB2GRAY);
    cv.morphologyEx(gray, blackhat, cv.MORPH_BLACKHAT, kernel);
    cv.threshold(blackhat, mask, SPEC.hairThreshold, 255, cv.THRESH_BINARY);
    const dst = new cv.Mat();
    cv.inpaint(src, mask, dst, SPEC.inpaintRadius, cv.INPAINT_TELEA);
    return dst;
  } finally {
    release(gray, blackhat, mask, kernel);
  }
}

/** contrast.py: CLAHE sobre el canal L de LAB (8 bits). */
export function clahe(cv: CV, src: Mat): Mat {
  const lab = new cv.Mat();
  const channels = new cv.MatVector();
  const merged = new cv.MatVector();
  const lOut = new cv.Mat();
  const labOut = new cv.Mat();
  const op = new cv.CLAHE(SPEC.claheClip, new cv.Size(SPEC.claheTiles, SPEC.claheTiles));
  let l: Mat = null;
  let a: Mat = null;
  let b: Mat = null;
  try {
    cv.cvtColor(src, lab, cv.COLOR_RGB2Lab);
    cv.split(lab, channels);
    l = channels.get(0);
    a = channels.get(1);
    b = channels.get(2);
    op.apply(l, lOut);
    merged.push_back(lOut);
    merged.push_back(a);
    merged.push_back(b);
    cv.merge(merged, labOut);
    const dst = new cv.Mat();
    cv.cvtColor(labOut, dst, cv.COLOR_Lab2RGB);
    return dst;
  } finally {
    release(lab, lOut, labOut, l, a, b);
    channels.delete();
    merged.delete();
    op.delete();
  }
}

export const STAGE_FNS: Record<Exclude<StageName, "decoded">, (cv: CV, src: Mat) => Mat> = {
  resize: resizePad,
  median,
  hair: removeHair,
  clahe,
};

/** Imagen RGB uint8 de 384×384 → tensor NHWC float32 en [0, 255] (el reescalado está en el grafo). */
export function toModelInput(img: RgbImage): Float32Array {
  if (img.width !== SPEC.size || img.height !== SPEC.size) throw new Error("La entrada del modelo debe medir 384×384.");
  const out = new Float32Array(img.data.length);
  for (let i = 0; i < img.data.length; i++) out[i] = img.data[i];
  return out;
}

export interface PreprocessResult {
  /** Imagen final (entrada del modelo) en RGB uint8. */
  image: RgbImage;
  /** Salida de cada etapa, solo si se pidió (diagnóstico y paridad). */
  stages?: Partial<Record<StageName, RgbImage>>;
}

/** Pipeline completo a partir de RGBA decodificado (el alfa se descarta). */
export function preprocessRgba(cv: CV, rgba: RgbaLike, keepStages = false): PreprocessResult {
  const stages: Partial<Record<StageName, RgbImage>> = {};
  let cur: Mat = rgbaToRgbMat(cv, rgba);
  try {
    if (keepStages) stages.decoded = matToRgb(cur);
    for (const name of ["resize", "median", "hair", "clahe"] as const) {
      const next = STAGE_FNS[name](cv, cur);
      release(cur);
      cur = next;
      if (keepStages) stages[name] = matToRgb(cur);
    }
    return { image: matToRgb(cur), ...(keepStages ? { stages } : {}) };
  } finally {
    release(cur);
  }
}

/** Aplica una sola etapa a una imagen dada (paridad aislada por etapa). */
export function applyStage(cv: CV, stage: Exclude<StageName, "decoded">, input: RgbImage): RgbImage {
  const src = rgbToMat(cv, input);
  let dst: Mat = null;
  try {
    dst = STAGE_FNS[stage](cv, src);
    return matToRgb(dst);
  } finally {
    release(src, dst);
  }
}

/** Comprueba que el manifiesto declara la misma especificación que implementa este módulo. */
export function checkManifestSpec(stages: Array<Record<string, any>>): string[] {
  const problems: string[] = [];
  const by = Object.fromEntries(stages.map((s) => [s.name, s]));
  const eq = (cond: boolean, msg: string) => {
    if (!cond) problems.push(msg);
  };
  eq(JSON.stringify(stages.map((s) => s.name)) === JSON.stringify(["resize", "median", "hair", "clahe"]), "orden de etapas");
  eq(by.resize?.interpolation === SPEC.interpolation && by.resize?.target?.[0] === SPEC.size, "resize");
  eq(JSON.stringify(by.resize?.padding?.value) === JSON.stringify(SPEC.padValue), "padding");
  eq(by.median?.ksize === SPEC.medianKsize, "mediana");
  eq(by.hair?.kernel?.size?.[0] === SPEC.hairKernel && by.hair?.kernel?.shape === "MORPH_CROSS", "kernel de vello");
  eq(by.hair?.threshold?.value === SPEC.hairThreshold, "umbral de vello");
  eq(by.hair?.inpaint?.radius === SPEC.inpaintRadius && by.hair?.inpaint?.method === "INPAINT_TELEA", "inpainting");
  eq(by.clahe?.clip_limit === SPEC.claheClip && by.clahe?.tile_grid_size?.[0] === SPEC.claheTiles, "CLAHE");
  return problems;
}
