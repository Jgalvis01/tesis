import { useEffect, useRef, useState } from "react";
import { pct } from "../lib/format";
import type { ModelManifest } from "../lib/manifest";
import { IconFlask, IconLayers, IconShield, IconTable, IconUpload } from "./Icons";

const num = (v: number, d = 2) => v.toLocaleString("es-CO", { minimumFractionDigits: d, maximumFractionDigits: d });
const IMG = "/img/ham";
const CREDIT = "Imágenes de HAM10000 (Tschandl et al., 2018), CC BY-NC 4.0; subconjunto de entrenamiento.";

const reducedMotion = () => typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

/** Muestra los elementos con data-reveal cuando entran en pantalla. */
function useReveal(root: React.RefObject<HTMLElement | null>, key: unknown) {
  useEffect(() => {
    const els = Array.from(root.current?.querySelectorAll<HTMLElement>("[data-reveal]:not(.is-visible)") ?? []);
    if (reducedMotion() || !("IntersectionObserver" in window)) {
      els.forEach((e) => e.classList.add("is-visible"));
      return;
    }
    const io = new IntersectionObserver(
      (entries) =>
        entries.forEach((en) => {
          if (en.isIntersecting) {
            en.target.classList.add("is-visible");
            io.unobserve(en.target);
          }
        }),
      { threshold: 0.15, rootMargin: "0px 0px -40px 0px" },
    );
    els.forEach((e) => io.observe(e));
    return () => io.disconnect();
  }, [root, key]);
}

/** Cifra que sube desde 0 cuando entra en pantalla. */
function CountUp({ value, decimals = 0, suffix = "" }: { value: number; decimals?: number; suffix?: string }) {
  const ref = useRef<HTMLSpanElement>(null);
  const [shown, setShown] = useState(reducedMotion() ? value : 0);
  useEffect(() => {
    if (reducedMotion()) return setShown(value);
    const el = ref.current;
    if (!el) return;
    let raf = 0;
    const io = new IntersectionObserver(([en]) => {
      if (!en.isIntersecting) return;
      io.disconnect();
      const t0 = performance.now();
      const dur = 1400;
      const tick = (t: number) => {
        const k = Math.min(1, (t - t0) / dur);
        setShown(value * (1 - Math.pow(1 - k, 3)));
        if (k < 1) raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
    });
    io.observe(el);
    return () => {
      io.disconnect();
      cancelAnimationFrame(raf);
    };
  }, [value]);
  return (
    <span ref={ref} aria-hidden="true">
      {num(shown, decimals)}
      {suffix}
    </span>
  );
}

const STAGES = [
  { key: "original", src: `${IMG}/pre_original.webp`, title: "Original", text: "Redimensionada a 384 × 384 px con relleno negro (INTER_AREA)." },
  { key: "mascara", src: `${IMG}/pre_mascara.webp`, title: "Máscara de vello", text: "Transformación black-hat con elemento en cruz de 17 × 17 y umbral 10." },
  { key: "inpainting", src: `${IMG}/pre_inpainting.webp`, title: "Inpainting", text: "Los píxeles marcados se rellenan con el método de Telea (radio 1)." },
  { key: "clahe", src: `${IMG}/pre_clahe.webp`, title: "CLAHE", text: "Ecualización adaptativa sobre la luminancia (límite 2,0; rejilla 8 × 8). Es la entrada del modelo." },
];

const CLASSES = [
  { code: "mel", name: "Melanoma", n: 1113, alert: true },
  { code: "nv", name: "Nevo melanocítico", n: 6705 },
  { code: "bcc", name: "Carcinoma basocelular", n: 514 },
  { code: "akiec", name: "Queratosis actínica", n: 327 },
  { code: "bkl", name: "Lesión queratósica benigna", n: 1099 },
  { code: "df", name: "Dermatofibroma", n: 115 },
  { code: "vasc", name: "Lesión vascular", n: 142 },
];

function PipelineViewer() {
  const [i, setI] = useState(0);
  const [auto, setAuto] = useState(!reducedMotion());
  useEffect(() => {
    if (!auto) return;
    const id = window.setInterval(() => setI((k) => (k + 1) % STAGES.length), 2800);
    return () => window.clearInterval(id);
  }, [auto]);
  const s = STAGES[i];
  return (
    <figure className="viewer" data-reveal="right">
      <div className="viewer-frame">
        {STAGES.map((st, k) => (
          <img
            key={st.key}
            src={st.src}
            alt={k === i ? `ISIC_0028086, melanoma con vello: etapa ${st.title}` : ""}
            aria-hidden={k === i ? undefined : true}
            className={k === i ? "is-on" : undefined}
            width={384}
            height={384}
            loading="lazy"
            decoding="async"
          />
        ))}
        <span className="viewer-scan" key={`scan-${i}`} aria-hidden="true" />
        <span className="viewer-tag mono">ISIC_0028086 · mel</span>
        <span className="viewer-step mono">
          {String(i + 1).padStart(2, "0")} / {String(STAGES.length).padStart(2, "0")}
        </span>
      </div>
      <div className="viewer-tabs" role="group" aria-label="Etapas del preprocesamiento">
        {STAGES.map((st, k) => (
          <button
            key={st.key}
            type="button"
            className={k === i ? "is-active" : undefined}
            aria-pressed={k === i}
            onClick={() => {
              setAuto(false);
              setI(k);
            }}
          >
            <span className="viewer-tab-n mono">{k + 1}</span> {st.title}
            {k === i && auto && <span className="viewer-tab-bar" key={`bar-${i}`} aria-hidden="true" />}
          </button>
        ))}
      </div>
      <figcaption>
        <strong>{s.title}.</strong> {s.text}
        <span className="credit">{CREDIT}</span>
      </figcaption>
    </figure>
  );
}

export function Landing({ manifest: m, modelReady }: { manifest: ModelManifest | null; modelReady: boolean }) {
  const root = useRef<HTMLDivElement>(null);
  useReveal(root, m);
  const alta = m?.test_metrics.alta_sensibilidad;

  return (
    <div className="landing" ref={root}>
      <a className="skip-link" href="#contenido">
        Saltar al contenido
      </a>
      <header className="land-nav">
        <a className="land-brand" href="#">
          <span className="brand-dot" aria-hidden="true" />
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
          <div className="hero-bg" aria-hidden="true">
            <img src={`${IMG}/hero_fondo.webp`} alt="" />
            <span className="blob blob-1" />
            <span className="blob blob-2" />
            <span className="blob blob-3" />
            {Array.from({ length: 14 }).map((_, k) => (
              <span
                key={k}
                className="bubble"
                style={{
                  ["--k" as string]: k,
                  ["--s" as string]: `${8 + ((k * 7) % 5) * 6}px`,
                  ["--t" as string]: `${9 + ((k * 5) % 7) * 1.3}s`,
                }}
              />
            ))}
          </div>
          <div className="hero-inner">
            <p className="hero-badge anim-in" style={{ ["--d" as string]: "0ms" }}>
              <span className="badge-pulse" aria-hidden="true" /> Prototipo de investigación · Modelo {m ? `v${m.version}` : "…"}
            </p>
            <h1 id="hero-titulo" className="anim-in" style={{ ["--d" as string]: "120ms" }}>
              Apoyo al diagnóstico
              <br />
              de <span className="hero-accent">melanoma</span>
            </h1>
            <p className="hero-sub anim-in" style={{ ["--d" as string]: "260ms" }}>
              Clasificación de imágenes dermatoscópicas en siete clases con aprendizaje profundo, ejecutada en el navegador. Las imágenes no salen de
              su dispositivo.
            </p>
            <div className="hero-cta anim-in" style={{ ["--d" as string]: "400ms" }}>
              <a className="btn btn-primary btn-lg btn-glow" href="#analisis">
                Iniciar análisis <span aria-hidden="true">→</span>
              </a>
              <a className="btn btn-light btn-lg" href="#acerca">
                Ver documentación
              </a>
            </div>
          </div>

          <aside className="live-card anim-in" style={{ ["--d" as string]: "650ms" }} aria-label="Parámetros del modelo">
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
            <div className="live-wave" aria-hidden="true">
              {Array.from({ length: 18 }).map((_, k) => (
                <span key={k} style={{ ["--k" as string]: k, ["--h" as string]: `${20 + ((k * 37) % 80)}%` }} />
              ))}
            </div>
          </aside>
        </section>

        <section className="metrics-band" aria-label="Cifras del proyecto">
          <div className="metric" data-reveal>
            <span className="metric-value mono">
              <CountUp value={10015} />
            </span>
            <span className="sr-only">10.015</span>
            <span className="metric-label">imágenes dermatoscópicas en HAM10000</span>
          </div>
          <div className="metric" data-reveal style={{ ["--d" as string]: "100ms" }}>
            <span className="metric-value mono">
              <CountUp value={7} />
            </span>
            <span className="sr-only">7</span>
            <span className="metric-label">clases de lesión</span>
          </div>
          {alta && (
            <>
              <div className="metric" data-reveal style={{ ["--d" as string]: "200ms" }}>
                <span className="metric-value mono">
                  <CountUp value={100 * alta.mel_sensitivity} decimals={1} suffix=" %" />
                </span>
                <span className="sr-only">{pct(alta.mel_sensitivity)}</span>
                <span className="metric-label">sensibilidad de melanoma en prueba (modo cribado)</span>
              </div>
              <div className="metric" data-reveal style={{ ["--d" as string]: "300ms" }}>
                <span className="metric-value mono">
                  <CountUp value={alta.mel_auc} decimals={3} />
                </span>
                <span className="sr-only">{num(alta.mel_auc, 3)}</span>
                <span className="metric-label">AUC de melanoma frente al resto en prueba</span>
              </div>
            </>
          )}
        </section>

        <section className="land-section framework" aria-labelledby="marco-titulo">
          <div className="framework-text" data-reveal="left">
            <p className="eyebrow">Cómo se procesa cada imagen</p>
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
          <PipelineViewer />
        </section>

        <section className="land-section classes" aria-labelledby="clases-titulo">
          <div className="section-head" data-reveal>
            <p className="eyebrow">Conjunto de datos</p>
            <h2 id="clases-titulo">Las siete clases que distingue el modelo</h2>
            <p>Ejemplos reales de HAM10000. Entre paréntesis, el número de imágenes de cada clase en el conjunto (10.015 en total).</p>
          </div>
          <ul className="class-grid">
            {CLASSES.map((c, k) => (
              <li key={c.code} className={`class-card${c.alert ? " is-alert" : ""}`} data-reveal style={{ ["--d" as string]: `${k * 70}ms` }}>
                <div className="class-img">
                  <img src={`${IMG}/clase_${c.code}.webp`} alt={`Ejemplo de ${c.name.toLowerCase()} (HAM10000)`} width={360} height={360} loading="lazy" decoding="async" />
                  <span className="class-code mono">{c.code}</span>
                </div>
                <div className="class-meta">
                  <strong>{c.name}</strong>
                  <span className="mono">({c.n.toLocaleString("es-CO")})</span>
                </div>
              </li>
            ))}
          </ul>
          <p className="credit credit-center">{CREDIT}</p>
        </section>

        <section className="land-section steps" aria-labelledby="pasos-titulo">
          <div className="section-head" data-reveal>
            <p className="eyebrow">Uso</p>
            <h2 id="pasos-titulo">Cómo funciona</h2>
          </div>
          <ol className="step-cards">
            {[
              { icon: <IconUpload size={20} />, t: "Cargue las imágenes", p: "Una imagen, varias, una carpeta o un ZIP. JPG, PNG, BMP o WebP; hasta 500 imágenes por carga." },
              { icon: <IconLayers size={20} />, t: "Elija el modo y analice", p: "Alta sensibilidad para cribado o equilibrado para menos falsas alarmas. El cambio de modo no repite el análisis." },
              { icon: <IconTable size={20} />, t: "Revise y exporte", p: "Tabla con sospecha, probabilidad y clasificación; detalle por imagen; exportación a CSV y JSON." },
            ].map((s, k) => (
              <li key={s.t} data-reveal data-n={`0${k + 1}`} style={{ ["--d" as string]: `${k * 120}ms` }}>
                <span className="step-icon">{s.icon}</span>
                <h3>{s.t}</h3>
                <p>{s.p}</p>
              </li>
            ))}
          </ol>
        </section>

        <section className="cta-band" aria-labelledby="cta-titulo" data-reveal>
          <div>
            <h2 id="cta-titulo">Analice sus imágenes dermatoscópicas</h2>
            <p>El modelo se descarga una vez (13 MB) y todo el procesamiento ocurre en su navegador.</p>
          </div>
          <a className="btn btn-primary btn-lg btn-glow" href="#analisis">
            Iniciar análisis <span aria-hidden="true">→</span>
          </a>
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
