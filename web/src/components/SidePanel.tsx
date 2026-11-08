import { duration, pct, plural } from "../lib/format";
import { MODES, type ModelManifest, type Mode } from "../lib/manifest";
import type { Analysis } from "../state/useAnalysis";

export function modeText(m: ModelManifest, mode: Mode): { title: string; text: string } {
  const t = m.test_metrics[mode];
  // Cifras exactas del conjunto de prueba (model_manifest.json → test_metrics), con un decimal.
  const sens = pct(t.mel_sensitivity);
  const spec = pct(t.mel_specificity);
  if (mode === "alta_sensibilidad") {
    return {
      title: "Alta sensibilidad (cribado)",
      text: `Detecta el ${sens} de los melanomas del conjunto de prueba, con más falsas alarmas (especificidad ${spec}).`,
    };
  }
  return { title: "Equilibrado", text: `Detecta el ${sens} de los melanomas con menos falsas alarmas (especificidad ${spec}).` };
}

export function ModePanel({ a }: { a: Analysis }) {
  const m = a.manifest;
  return (
    <section className="card" aria-labelledby="modo-titulo">
      <h2 id="modo-titulo" className="card-title">
        2. Modo de decisión
      </h2>
      <p className="card-sub">Cambiar de modo recalcula las decisiones al instante, sin volver a analizar las imágenes.</p>
      {m ? (
        <fieldset className="mode-options">
          <legend className="sr-only">Modo de decisión</legend>
          {MODES.map((mode) => {
            const { title, text } = modeText(m, mode);
            return (
              <label className="mode-option" key={mode}>
                <input
                  type="radio"
                  name="modo"
                  value={mode}
                  checked={a.mode === mode}
                  onChange={() => a.setMode(mode)}
                  data-testid={`mode-${mode}`}
                />
                <span>
                  <strong>
                    {title}
                    {mode === m.default_mode && <span className="badge badge-neutral">Por defecto</span>}
                  </strong>
                  <span>{text}</span>{" "}
                  <span className="small">Umbral de melanoma: {m.thresholds[mode].toLocaleString("es-CO")}.</span>
                </span>
              </label>
            );
          })}
        </fieldset>
      ) : (
        <p className="muted">Cargando…</p>
      )}
    </section>
  );
}

export function ProcessPanel({ a }: { a: Analysis }) {
  const p = a.progress;
  const processing = a.phase === "processing";
  const pendingN = a.pending.length;
  const ready = a.model.status === "ready";
  const avg = p && p.done ? p.msSum / Math.max(1, p.done) : NaN;
  const eta = p ? avg * (p.total - p.done) : NaN;
  const pctDone = p && p.total ? (100 * p.done) / p.total : 0;

  return (
    <section className="card" aria-labelledby="proc-titulo">
      <h2 id="proc-titulo" className="card-title">
        3. Analizar
      </h2>
      <ModelStatus a={a} />

      {processing && p ? (
        <div style={{ marginTop: 16 }}>
          <div
            className="progress"
            role="progressbar"
            aria-label="Progreso del análisis"
            aria-valuemin={0}
            aria-valuemax={p.total}
            aria-valuenow={p.done}
          >
            <div style={{ width: `${pctDone}%` }} />
          </div>
          <div className="progress-row" aria-live="polite" data-testid="progress-text">
            <span>
              <strong>
                {p.done} / {p.total}
              </strong>{" "}
              imágenes
            </span>
            <span>Tiempo restante estimado: {Number.isFinite(eta) ? duration(eta) : "calculando…"}</span>
          </div>
          <button type="button" className="btn" onClick={a.cancel} data-testid="cancel">
            Cancelar
          </button>
        </div>
      ) : (
        <div className="btn-row" style={{ marginTop: 16 }}>
          <button
            type="button"
            className="btn btn-primary"
            onClick={a.process}
            disabled={!ready || pendingN === 0 || a.reading}
            data-testid="process"
          >
            {a.results.size > 0 && pendingN > 0
              ? `Analizar las ${plural(pendingN, "restante", "restantes")}`
              : pendingN > 0
                ? `Analizar ${plural(pendingN, "imagen", "imágenes")}`
                : "Analizar"}
          </button>
          <button type="button" className="btn btn-ghost" onClick={a.reset} disabled={a.phase === "idle"} data-testid="reset">
            Nueva carga
          </button>
        </div>
      )}
      {a.phase === "done" && a.cancelled && (
        <p className="small muted" role="status" style={{ marginTop: 12 }}>
          Análisis cancelado: se muestran las {plural(a.results.size, "imagen procesada", "imágenes procesadas")}.
        </p>
      )}
      {!processing && <p className="small muted" style={{ marginTop: 12 }}>Las imágenes se procesan en este dispositivo, una a una.</p>}
    </section>
  );
}

function ModelStatus({ a }: { a: Analysis }) {
  const s = a.model;
  if (s.status === "loading")
    return (
      <p className="model-status" role="status" data-testid="model-status">
        <span className="dot busy" /> Cargando el modelo (13 MB, solo la primera vez)…
      </p>
    );
  if (s.status === "error")
    return (
      <p className="model-status" role="alert" data-testid="model-status">
        <span className="dot err" /> No se pudo cargar el modelo: {s.message}
      </p>
    );
  return (
    <p className="model-status" role="status" data-testid="model-status">
      <span className="dot ok" /> Modelo listo{" "}
      <span className="small">
        (WASM, {plural(s.info.threads, "hilo", "hilos")})
      </span>
    </p>
  );
}
