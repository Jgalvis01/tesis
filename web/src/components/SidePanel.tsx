import { useState } from "react";
import { duration, pct, plural } from "../lib/format";
import { MODES, type ModelManifest, type Mode } from "../lib/manifest";
import type { Analysis } from "../state/useAnalysis";
import { IconDoc, IconInfo, IconLayers, IconLesion, IconPlay, IconReset, IconSliders, IconStop, IconTable, IconUpload } from "./Icons";

const num = (v: number, d = 2) => v.toLocaleString("es-CO", { minimumFractionDigits: d, maximumFractionDigits: d });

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

/* ---------- Barra lateral: navegación, modo de decisión y parámetros del modelo ---------- */

const NAV = [
  { id: "carga-titulo", label: "Carga de imágenes", icon: <IconUpload size={18} /> },
  { id: "proc-titulo", label: "Análisis", icon: <IconLayers /> },
  { id: "res-titulo", label: "Resultados", icon: <IconTable /> },
];

export function Sidebar({ a, route }: { a: Analysis; route: "analisis" | "acerca" | "inicio" }) {
  const [active, setActive] = useState("carga-titulo");
  const m = a.manifest;
  const n = a.accepted.length;
  const go = (id: string) => {
    setActive(id);
    document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  return (
    <aside className="sidebar no-print" aria-label="Panel de control">
      <div className="project-card">
        <span className="project-icon">
          <IconLesion size={20} />
        </span>
        <div>
          <div className="project-title">Sesión local</div>
          <div className="project-sub">
            {n ? plural(n, "imagen cargada", "imágenes cargadas") : "Sin imágenes"} · {m ? `v${m.version}` : "…"}
          </div>
        </div>
      </div>

      <nav className="side-nav" aria-label="Secciones">
        <ul>
          {NAV.map((it) => (
            <li key={it.id}>
              {route === "acerca" ? (
                <a href="#analisis">
                  {it.icon} {it.label}
                </a>
              ) : (
                <button
                  type="button"
                  className={active === it.id ? "is-active" : undefined}
                  aria-current={active === it.id ? "true" : undefined}
                  onClick={() => go(it.id)}
                  disabled={it.id === "res-titulo" && a.results.size === 0}
                >
                  {it.icon} {it.label}
                </button>
              )}
            </li>
          ))}
          <li>
            <a href="#acerca" className={route === "acerca" ? "is-active" : undefined}>
              <IconDoc /> Documentación
            </a>
          </li>
        </ul>
      </nav>

      <ModePanel a={a} />

      {m && (
        <section className="side-section" aria-labelledby="param-titulo">
          <h2 id="param-titulo" className="side-heading side-heading-accent">
            <IconSliders size={14} /> Parámetros del modelo
          </h2>
          <dl className="param-list">
            <div>
              <dt>Arquitectura</dt>
              <dd>MobileNetV3L</dd>
            </div>
            <div>
              <dt>Entrada</dt>
              <dd>384 × 384</dd>
            </div>
            <div>
              <dt>Temperatura (T)</dt>
              <dd>{num(m.temperature)}</dd>
            </div>
            <div>
              <dt>Umbral equilibrado</dt>
              <dd>{num(m.thresholds.equilibrado)}</dd>
            </div>
            <div>
              <dt>Umbral alta sens.</dt>
              <dd>{num(m.thresholds.alta_sensibilidad)}</dd>
            </div>
            <div>
              <dt>Baja confianza</dt>
              <dd>&lt; {num(m.low_confidence_below)}</dd>
            </div>
          </dl>
        </section>
      )}

      {route !== "acerca" && (
        <button type="button" className="btn btn-primary btn-block side-reset" onClick={a.reset} disabled={a.phase === "idle"} data-testid="reset">
          <IconReset size={16} /> Nueva carga
        </button>
      )}
    </aside>
  );
}

export function ModePanel({ a }: { a: Analysis }) {
  const m = a.manifest;
  return (
    <section className="side-section" aria-labelledby="modo-titulo">
      <h2 id="modo-titulo" className="side-heading">
        Modo de decisión
      </h2>
      <p className="side-note">Cambiar de modo recalcula las decisiones al instante, sin volver a analizar las imágenes.</p>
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
                  <span className="mode-threshold">
                    Umbral <span className="mono">{num(m.thresholds[mode])}</span>
                  </span>
                  <span className="mode-desc">{text}</span>
                </span>
              </label>
            );
          })}
        </fieldset>
      ) : (
        <p className="muted small">Cargando…</p>
      )}
    </section>
  );
}

/* ---------- Referencia de variables (tarjetas sobre el lienzo) ---------- */

export function VariableReference({ a }: { a: Analysis }) {
  const m = a.manifest;
  const t = m ? num(m.thresholds[a.mode]) : "…";
  const low = m ? num(m.low_confidence_below) : "…";
  const cards = [
    { title: "Probabilidad calibrada", unit: "%", text: "Salida del modelo ajustada con escalado de temperatura. Expresa la confianza del modelo, no el riesgo clínico." },
    { title: "Umbral de melanoma", unit: `t = ${t}`, text: "Si la probabilidad calibrada de melanoma lo alcanza, la imagen se marca con sospecha." },
    { title: "Clasificación", unit: "regla", text: "Melanoma si hay sospecha; si no, la clase más probable entre las otras seis." },
    { title: "Baja confianza", unit: `< ${low}`, text: "Aviso cuando ninguna clase alcanza esa probabilidad. Es independiente de la sospecha." },
  ];
  return (
    <section className="var-ref no-print" aria-labelledby="ref-titulo">
      <h2 id="ref-titulo" className="var-ref-title">
        <IconInfo size={16} /> Referencia de variables
      </h2>
      <ul className="var-cards">
        {cards.map((c) => (
          <li key={c.title} className="var-card">
            <div className="var-card-head">
              <strong>{c.title}</strong>
              <span className="mono">{c.unit}</span>
            </div>
            <p>{c.text}</p>
          </li>
        ))}
      </ul>
    </section>
  );
}

/* ---------- Barra de control del análisis ---------- */

export function ProcessPanel({ a }: { a: Analysis }) {
  const p = a.progress;
  const processing = a.phase === "processing";
  const pendingN = a.pending.length;
  const ready = a.model.status === "ready";
  const avg = p && p.done ? p.msSum / Math.max(1, p.done) : NaN;
  const eta = p ? avg * (p.total - p.done) : NaN;
  const pctDone = p && p.total ? (100 * p.done) / p.total : a.results.size && !pendingN ? 100 : 0;

  return (
    <section className="control-bar" aria-labelledby="proc-titulo">
      <div className="control-buttons">
        {processing && p ? (
          <button type="button" className="round-btn" onClick={a.cancel} data-testid="cancel" aria-label="Cancelar">
            <IconStop />
            <span className="round-btn-label">Cancelar</span>
          </button>
        ) : (
          <button
            type="button"
            className="play-btn"
            onClick={a.process}
            disabled={!ready || pendingN === 0 || a.reading}
            data-testid="process"
          >
            <IconPlay size={18} />
            <span>
              {a.results.size > 0 && pendingN > 0
                ? `Analizar las ${plural(pendingN, "restante", "restantes")}`
                : pendingN > 0
                  ? `Analizar ${plural(pendingN, "imagen", "imágenes")}`
                  : "Analizar"}
            </span>
          </button>
        )}
      </div>

      <div className="control-progress">
        <div className="control-progress-head">
          <h2 id="proc-titulo" className="control-label">
            Progreso del análisis
          </h2>
          {processing && p ? (
            <span className="mono control-eta">Restante: {Number.isFinite(eta) ? duration(eta) : "calculando…"}</span>
          ) : (
            <span className="mono control-eta">{a.results.size ? plural(a.results.size, "analizada", "analizadas") : "En espera"}</span>
          )}
        </div>
        {processing && p ? (
          <>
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
          </>
        ) : (
          <>
            <div className="progress progress-idle" aria-hidden="true">
              <div style={{ width: `${pctDone}%` }} />
            </div>
            <p className="control-hint">
              {a.phase === "done" && a.cancelled ? (
                <span role="status">Análisis cancelado: se muestran las {plural(a.results.size, "imagen procesada", "imágenes procesadas")}.</span>
              ) : (
                "Las imágenes se procesan en este dispositivo, una a una."
              )}
            </p>
          </>
        )}
      </div>

      <ModelStatus a={a} />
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
      <span className="dot ok" /> <span className="status-strong">Modelo listo</span>{" "}
      <span className="small">(WASM, {plural(s.info.threads, "hilo", "hilos")})</span>
    </p>
  );
}
