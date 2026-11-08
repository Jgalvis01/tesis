const fmt = (v: number, digits: number) => v.toLocaleString("es-CO", { minimumFractionDigits: digits, maximumFractionDigits: digits });

/** Porcentaje; por debajo de la resolución mostrada escribe «< 0,1 %» en vez de «0,0 %». */
export const pct = (p: number, digits = 1) => {
  const v = 100 * p;
  const min = 10 ** -digits;
  if (v > 0 && v < min) return `< ${fmt(min, digits)} %`;
  return `${fmt(v, digits)} %`;
};

export const pctRound = (p: number) => `${Math.round(100 * p)} %`;

export function duration(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return "—";
  const s = Math.round(ms / 1000);
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  return `${m} min ${String(s % 60).padStart(2, "0")} s`;
}

export const plural = (n: number, one: string, many: string) => `${n.toLocaleString("es-CO")} ${n === 1 ? one : many}`;
