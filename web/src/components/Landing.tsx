import { pct } from "../lib/format";
import type { ModelManifest } from "../lib/manifest";
import { IconFlask, IconLayers, IconShield, IconTable, IconUpload } from "./Icons";

const num = (v: number, d = 2) => v.toLocaleString("es-CO", { minimumFractionDigits: d, maximumFractionDigits: d });

export function Landing({ manifest: m, modelReady }: { manifest: ModelManifest | null; modelReady: boolean }) {
  const alta = m?.test_metrics.alta_sensibilidad;
  return (
    <div className="landing">
      <a className="skip-link" href="#contenido">
        Saltar al contenido
      </a>
      <header className="land-nav">
        <a className="land-brand" href="#">
          Detector de melanoma
        </a>
        <nav aria-label="Principal" className="land-links">
          <a href="#" aria-current="page" className="is-active">
            Inicio
          </a>
          <a href="#analisis">Análisis</a>
          <a href="#acerca">Documentación</a>
        </nav>
        <a className="btn btn-primary btn-sm" href="#analisis">
          Comenzar
        </a>
      </header>

      <main id="contenido" tabIndex={-1}>
        <section className="hero" aria-labelledby="hero-titulo">
          <div className="hero-inner">
            <p className="hero-badge">Prototipo de investigación · Modelo {m ? `v${m.version}` : "…"}</p>
            <h1 id="hero-titulo">
              Apoyo al diagnóstico
              <br />
              de <span className="hero-accent">melanoma</span>
            </h1>
            <p className="hero-sub">
              Clasificación de imágenes dermatoscópicas en siete clases con aprendizaje profundo, ejecutada en el navegador. Las imágenes no salen de
              su dispositivo.
            </p>
            <div className="hero-cta">
              <a className="btn btn-primary btn-lg" href="#analisis">
                Iniciar análisis
              </a>
              <a className="btn btn-light btn-lg" href="#acerca">
                Ver documentación
              </a>
            </div>
          </div>

          <aside className="live-card" aria-label="Parámetros del modelo">
            <div className="live-card-head">
              <span>Parámetros del modelo</span>
              <span className={`live-dot${modelReady ? " is-ready" : ""}`} title={modelReady ? "Modelo cargado" : "Cargando el modelo"} />
            </div>
            <dl>
              <div>
                <dt>Arquitectura</dt>
                <dd>MobileNetV3L</dd>
              </div>
              <div>
                <dt>Entrada</dt>
                <dd>384 × 384</dd>
              </div>
              <div>
                <dt>Temperatura</dt>
                <dd>{m ? num(m.temperature) : "…"}</dd>
              </div>
              <div>
                <dt>Umbral (cribado)</dt>
                <dd>{m ? num(m.thresholds.alta_sensibilidad) : "…"}</dd>
              </div>
            </dl>
          </aside>
        </section>

        <section className="land-section framework" aria-labelledby="marco-titulo">
          <div className="framework-text">
            <h2 id="marco-titulo">Marco computacional</h2>
            <p>
              Cada imagen pasa por la misma cadena de preprocesamiento usada en el entrenamiento: redimensionado a 384 × 384 px, filtro de mediana,
              eliminación de vello por transformación <em>black-hat</em> e <em>inpainting</em>, y CLAHE sobre la luminancia. Una red MobileNetV3Large
              preentrenada en ImageNet y ajustada con HAM10000 estima la probabilidad de cada una de las siete clases.
            </p>
            <p>
              Las probabilidades se calibran con escalado de temperatura y la sospecha de melanoma se decide con un umbral fijado en validación. El
              modo de cribado prioriza no dejar pasar melanomas
              {alta ? (
                <>
                  : en el conjunto de prueba detectó el {pct(alta.mel_sensitivity)} con especificidad de {pct(alta.mel_specificity)}.
                </>
              ) : (
                "."
              )}
            </p>
            <p className="framework-badge">
              <span className="framework-badge-icon">
                <IconFlask size={16} />
              </span>
              Evaluado en HAM10000 e ISIC 2018
            </p>
          </div>
          <figure className="framework-figure">
            <PipelineArt />
            <figcaption>Cadena de inferencia en el navegador: OpenCV.js para el preprocesamiento y ONNX Runtime Web para la red.</figcaption>
          </figure>
        </section>

        <section className="land-section steps" aria-labelledby="pasos-titulo">
          <h2 id="pasos-titulo">Cómo funciona</h2>
          <ol className="step-cards">
            <li>
              <span className="step-icon">
                <IconUpload size={20} />
              </span>
              <h3>Cargue las imágenes</h3>
              <p>Una imagen, varias, una carpeta o un ZIP. JPG, PNG, BMP o WebP; hasta 500 imágenes por carga.</p>
            </li>
            <li>
              <span className="step-icon">
                <IconLayers size={20} />
              </span>
              <h3>Elija el modo y analice</h3>
              <p>Alta sensibilidad para cribado o equilibrado para menos falsas alarmas. El cambio de modo no repite el análisis.</p>
            </li>
            <li>
              <span className="step-icon">
                <IconTable size={20} />
              </span>
              <h3>Revise y exporte</h3>
              <p>Tabla con sospecha, probabilidad y clasificación; detalle por imagen; exportación a CSV y JSON.</p>
            </li>
          </ol>
        </section>
      </main>

      <footer className="land-footer">
        <p>
          <IconShield size={16} /> <strong>Herramienta de apoyo con fines de investigación.</strong> No reemplaza el diagnóstico de un dermatólogo.
        </p>
        <p className="muted small">
          Trabajo de grado · Ingeniería de Sistemas y Computación · Pontificia Universidad Javeriana Cali · Datos: HAM10000 (Tschandl et al., 2018),
          CC BY-NC 4.0.
        </p>
      </footer>
    </div>
  );
}

/** Ilustración propia (SVG): lesión estilizada → preprocesamiento → red → probabilidades. */
function PipelineArt() {
  const bars = [0.12, 0.08, 0.2, 0.05, 0.62, 0.3, 0.04];
  return (
    <svg className="pipeline-art" viewBox="0 0 480 360" role="img" aria-label="Esquema de la cadena de inferencia">
      <defs>
        <radialGradient id="lesion" cx="45%" cy="45%" r="60%">
          <stop offset="0" stopColor="#3b2a2a" />
          <stop offset="0.55" stopColor="#6b4a3e" />
          <stop offset="1" stopColor="#c99a82" />
        </radialGradient>
        <linearGradient id="panel" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#0d2b36" />
          <stop offset="1" stopColor="#123d4a" />
        </linearGradient>
        <radialGradient id="glow" cx="50%" cy="40%" r="60%">
          <stop offset="0" stopColor="#22d3ee" stopOpacity="0.28" />
          <stop offset="1" stopColor="#22d3ee" stopOpacity="0" />
        </radialGradient>
      </defs>
      <rect width="480" height="360" rx="6" fill="url(#panel)" />
      <rect width="480" height="360" rx="6" fill="url(#glow)" />
      {Array.from({ length: 12 }).map((_, i) => (
        <line key={`v${i}`} x1={40 * i} y1="0" x2={40 * i} y2="360" stroke="#22d3ee" strokeOpacity="0.06" />
      ))}
      {Array.from({ length: 9 }).map((_, i) => (
        <line key={`h${i}`} x1="0" y1={40 * i} x2="480" y2={40 * i} stroke="#22d3ee" strokeOpacity="0.06" />
      ))}
      {/* Campo dermatoscópico */}
      <circle cx="104" cy="150" r="72" fill="#e9c8b4" />
      <circle cx="104" cy="150" r="72" fill="none" stroke="#000" strokeOpacity="0.55" strokeWidth="10" />
      <path d="M78 118c18-20 52-14 62 6s4 46-16 56-48 6-56-14-8-30 10-48Z" fill="url(#lesion)" />
      <path d="M60 120l40 50M70 190l60-80M120 108l12 70" stroke="#3a2418" strokeWidth="1.4" strokeOpacity="0.7" />
      {/* Etapas */}
      {["Mediana", "Vello", "CLAHE"].map((t, i) => (
        <g key={t} transform={`translate(196 ${92 + i * 42})`}>
          <rect width="92" height="30" rx="4" fill="#0b1f28" stroke="#22d3ee" strokeOpacity="0.55" />
          <text x="46" y="20" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontSize="12" fill="#a5f3fc">
            {t}
          </text>
        </g>
      ))}
      <path d="M180 150h12M288 150h16" stroke="#22d3ee" strokeWidth="1.5" />
      {/* Red */}
      {[0, 1, 2, 3].map((i) => (
        <rect key={i} x={308 + i * 16} y={110 + i * 6} width="10" height={80 - i * 12} rx="2" fill="#22d3ee" fillOpacity={0.35 + i * 0.15} />
      ))}
      <path d="M372 150h12" stroke="#22d3ee" strokeWidth="1.5" />
      {/* Probabilidades */}
      {bars.map((v, i) => (
        <rect key={i} x={390} y={98 + i * 15} width={70 * v + 2} height="9" rx="2" fill={i === 4 ? "#fb923c" : "#67e8f9"} fillOpacity={i === 4 ? 1 : 0.7} />
      ))}
      <text x="24" y="320" fontFamily="JetBrains Mono, monospace" fontSize="12" fill="#67e8f9" fillOpacity="0.8">
        p_cal = softmax(z / T) · 7 clases
      </text>
      <text x="456" y="320" textAnchor="end" fontFamily="JetBrains Mono, monospace" fontSize="12" fill="#fdba74">
        mel ≥ t
      </text>
    </svg>
  );
}
