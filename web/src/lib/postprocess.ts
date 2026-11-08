// Posprocesamiento: calibración por temperatura, regla de decisión con umbral MEL, top-3 y baja confianza.
// Funciones puras, sin dependencias de React. Replican `training/scripts/phase_e2.py`
// (`probs_to_log`, `softmax_T`, `apply_mel_threshold`).

export const PROB_EPS = 1e-12;
export const LOW_CONFIDENCE_BELOW = 0.4;

/** p_cal = softmax(log(clip(p, 1e-12, 1)) / T), en doble precisión. */
export function calibrate(probs: ArrayLike<number>, T: number): number[] {
  if (!(T > 0)) throw new Error("La temperatura debe ser positiva.");
  const z = Array.from(probs, (p) => Math.log(Math.min(Math.max(p, PROB_EPS), 1)) / T);
  const zmax = Math.max(...z);
  const e = z.map((v) => Math.exp(v - zmax));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Índice del máximo; en empate gana el primero (igual que `numpy.argmax`). */
export function argmax(values: ArrayLike<number>, exclude = -1): number {
  let best = -1;
  let bestVal = -Infinity;
  for (let i = 0; i < values.length; i++) {
    if (i === exclude) continue;
    if (values[i] > bestVal) {
      bestVal = values[i];
      best = i;
    }
  }
  return best;
}

/** mel si p_cal[mel] >= t; si no, argmax de las otras clases. */
export function decide(pCal: ArrayLike<number>, threshold: number, melIndex: number): number {
  return pCal[melIndex] >= threshold ? melIndex : argmax(pCal, melIndex);
}

export interface TopK {
  index: number;
  p: number;
}

/** Las k clases más probables, de mayor a menor (empates por índice menor). */
export function topK(pCal: ArrayLike<number>, k = 3): TopK[] {
  return Array.from(pCal, (p, index) => ({ index, p }))
    .sort((a, b) => b.p - a.p || a.index - b.index)
    .slice(0, k);
}

export function isLowConfidence(pCal: ArrayLike<number>, below = LOW_CONFIDENCE_BELOW): boolean {
  return Math.max(...Array.from(pCal)) < below;
}

export interface Decision {
  predIndex: number;
  melSuspected: boolean;
  pMel: number;
  threshold: number;
}

export interface Assessment {
  pCal: number[];
  top3: TopK[];
  lowConfidence: boolean;
  argmaxIndex: number;
}

/** Lo que no depende del modo: se calcula una vez por imagen y se guarda. */
export function assess(probsRaw: ArrayLike<number>, T: number, lowBelow = LOW_CONFIDENCE_BELOW): Assessment {
  const pCal = calibrate(probsRaw, T);
  return { pCal, top3: topK(pCal, 3), lowConfidence: isLowConfidence(pCal, lowBelow), argmaxIndex: argmax(pCal) };
}

/** Decisión para un modo: barata, se recalcula al cambiar de modo sin volver a inferir. */
export function decisionFor(pCal: ArrayLike<number>, threshold: number, melIndex: number): Decision {
  const predIndex = decide(pCal, threshold, melIndex);
  return { predIndex, melSuspected: predIndex === melIndex, pMel: pCal[melIndex], threshold };
}
