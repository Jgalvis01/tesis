import { useEffect, useState } from "react";
import { About } from "./components/About";
import { IconLesion, IconShield } from "./components/Icons";
import { Results } from "./components/Results";
import { ModePanel, ProcessPanel } from "./components/SidePanel";
import { UploadPanel } from "./components/UploadPanel";
import { useAnalysis } from "./state/useAnalysis";

function useHashRoute() {
  const [hash, setHash] = useState(() => window.location.hash);
  useEffect(() => {
    const on = () => setHash(window.location.hash);
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return hash;
}

export function App() {
  const a = useAnalysis();
  const route = useHashRoute();
  const about = route === "#acerca";

  useEffect(() => {
    document.title = about ? "Acerca del modelo · Apoyo al diagnóstico de melanoma" : "Sistema de apoyo al diagnóstico de melanoma";
    window.scrollTo(0, 0);
  }, [about]);

  return (
    <>
      <a className="skip-link" href="#contenido">
        Saltar al contenido
      </a>
      <header className="site-header">
        <div className="container">
          <div className="brand">
            <span className="brand-mark">
              <IconLesion />
            </span>
            <div>
              <h1>Sistema de apoyo al diagnóstico de melanoma</h1>
              <p>Prototipo de investigación — Trabajo de grado, Pontificia Universidad Javeriana Cali</p>
            </div>
          </div>
          <nav className="header-nav" aria-label="Principal">
            {about ? <a href="#">Volver al análisis</a> : <a href="#acerca">Acerca del modelo</a>}
          </nav>
        </div>
      </header>
      <aside className="disclaimer" aria-label="Aviso importante">
        <div className="container">
          <IconShield />
          <p style={{ margin: 0 }}>
            <strong>Herramienta de apoyo con fines de investigación.</strong> No reemplaza el diagnóstico de un dermatólogo. Las imágenes se
            procesan en este dispositivo y no se envían a ningún servidor.
          </p>
        </div>
      </aside>

      <main id="contenido" tabIndex={-1}>
        <div className="container">
          {about ? (
            <About manifest={a.manifest} />
          ) : (
            <div className="stack">
              <div className="grid-2 no-print">
                <UploadPanel a={a} />
                <div className="stack">
                  <ModePanel a={a} />
                  <ProcessPanel a={a} />
                </div>
              </div>
              {a.manifest && <Results a={a} />}
            </div>
          )}
        </div>
      </main>
      <footer className="site-footer">
        <div className="container">
          {a.manifest ? (
            <>
              Modelo {a.manifest.name} v{a.manifest.version} · MobileNetV3Large, 384 px · Datos: HAM10000 (Tschandl et al., 2018), CC BY-NC 4.0.
            </>
          ) : (
            "Cargando la información del modelo…"
          )}
        </div>
      </footer>
    </>
  );
}
