import { describe, expect, it } from "vitest";
import { argmax, assess, calibrate, decide, decisionFor, isLowConfidence, topK } from "./postprocess";

const MEL = 4;
const T = 3.2933464365810954;

/** Referencia en doble precisión de training/scripts/phase_e2.py: softmax(log(clip(p, 1e-12, 1)) / T). */
function refCalibrate(p: number[], t: number) {
  const z = p.map((v) => Math.log(Math.min(Math.max(v, 1e-12), 1)) / t);
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

describe("calibrate", () => {
  it("suma 1 y conserva el argmax", () => {
    const p = [0.05, 0.1, 0.05, 0.02, 0.18, 0.55, 0.05];
    const c = calibrate(p, T);
    expect(c.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(argmax(c)).toBe(argmax(p));
  });

  it("T > 1 suaviza las probabilidades", () => {
    const p = [0.01, 0.01, 0.01, 0.01, 0.9, 0.05, 0.01];
    expect(calibrate(p, T)[MEL]).toBeLessThan(0.9);
    expect(calibrate(p, T)[MEL]).toBeGreaterThan(1 / 7);
  });

  it("T = 1 devuelve las probabilidades normalizadas", () => {
    const p = [0.1, 0.2, 0.3, 0.1, 0.1, 0.1, 0.1];
    calibrate(p, 1).forEach((v, i) => expect(v).toBeCloseTo(p[i], 12));
  });

  it("recorta p = 0 a 1e-12 como en Python", () => {
    const p = [0, 0, 0, 0, 0.5, 0.5, 0];
    const c = calibrate(p, T);
    c.forEach((v, i) => expect(v).toBeCloseTo(refCalibrate(p, T)[i], 14));
    expect(c[0]).toBeGreaterThan(0);
  });

  it("rechaza T no positiva", () => {
    expect(() => calibrate([1, 0, 0, 0, 0, 0, 0], 0)).toThrow();
  });
});

describe("decide (regla de decisión)", () => {
  const base = [0.05, 0.1, 0.25, 0.02, 0.2, 0.33, 0.05];

  it("p_mel exactamente igual al umbral → melanoma (≥)", () => {
    expect(decide(base, 0.2, MEL)).toBe(MEL);
  });

  it("p_mel justo por debajo del umbral → argmax de las otras 6", () => {
    expect(decide(base, 0.2000001, MEL)).toBe(5);
  });

  it("si mel es el argmax pero está bajo el umbral, gana la siguiente clase", () => {
    const p = [0.05, 0.1, 0.1, 0.02, 0.5, 0.18, 0.05];
    expect(decide(p, 0.6, MEL)).toBe(5);
  });

  it("empate entre otras clases: gana el índice menor (numpy.argmax)", () => {
    const p = [0.3, 0.3, 0.1, 0.1, 0.05, 0.1, 0.05];
    expect(decide(p, 0.2, MEL)).toBe(0);
  });

  it("los dos modos: 0.11 detecta lo que 0.20 no", () => {
    const p = [0.05, 0.05, 0.2, 0.02, 0.15, 0.48, 0.05];
    expect(decisionFor(p, 0.11, MEL).melSuspected).toBe(true);
    expect(decisionFor(p, 0.2, MEL).melSuspected).toBe(false);
    expect(decisionFor(p, 0.2, MEL).predIndex).toBe(5);
    expect(decisionFor(p, 0.11, MEL).pMel).toBe(0.15);
  });
});

describe("topK y baja confianza", () => {
  it("top-3 ordenado de mayor a menor", () => {
    const t = topK([0.1, 0.4, 0.05, 0.05, 0.3, 0.05, 0.05], 3);
    expect(t.map((x) => x.index)).toEqual([1, 4, 0]);
  });

  it("baja confianza si la máxima calibrada < 0.40", () => {
    expect(isLowConfidence([0.39, 0.2, 0.1, 0.1, 0.1, 0.06, 0.05])).toBe(true);
    expect(isLowConfidence([0.4, 0.2, 0.1, 0.1, 0.1, 0.05, 0.05])).toBe(false);
  });

  it("assess calcula sobre las probabilidades calibradas", () => {
    const raw = [0.01, 0.01, 0.01, 0.01, 0.01, 0.94, 0.01];
    const a = assess(raw, T);
    expect(a.argmaxIndex).toBe(5);
    expect(a.pCal[5]).toBeLessThan(0.94);
    expect(a.lowConfidence).toBe(isLowConfidence(a.pCal));
  });
});
