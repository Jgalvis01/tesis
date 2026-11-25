import { useEffect, useState } from "react";
import { flushSync } from "react-dom";
import { About } from "./components/About";
import { IconShield } from "./components/Icons";
import { Landing } from "./components/Landing";
import { Results } from "./components/Results";
import { ProcessPanel, Sidebar, VariableReference } from "./components/SidePanel";
import { UploadPanel } from "./components/UploadPanel";
import { useAnalysis } from "./state/useAnalysis";

type Route = "inicio" | "analisis" | "acerca";

const SUPPORTS_VT = typeof document !== "undefined" && "startViewTransition" in document;

function useHashRoute(): Route {
  const read = (): Route => (window.location.hash === "#analisis" ? "analisis" : window.location.hash === "#acerca" ? "acerca" : "inicio");
  const [route, setRoute] = useState<Route>(read);
  useEffect(() => {
    // Transición entre vistas con la View Transitions API (fundido y desplazamiento, ver motion.css).
    // Sin soporte o con movimiento reducido, el cambio es inmediato y el contenido usa la animación .page-enter.
    const on = () => {
      const next = read();
      const doc = document as Document & { startViewTransition?: (cb: () => void) => unknown };
      const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
      if (doc.startViewTransition && !reduce) doc.startViewTransition(() => flushSync(() => setRoute(next)));
      else setRoute(next);
    };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return route;
}

const TITLES: Record<Route, string> = {
  inicio: "Sistema de apoyo al diagnóstico de melanoma",
  analisis: "Análisis · Apoyo al diagnóstico de melanoma",
  acerca: "Acerca del modelo · Apoyo al diagnóstico de melanoma",
};

export function App() {
  const a = useAnalysis();
  const route = useHashRoute();

  useEffect(() => {
    document.title = TITLES[route];
    window.scrollTo(0, 0);
  }, [route]);

  if (route === "inicio") return <Landing manifest={a.manifest} modelReady={a.model.status === "ready"} />;

  const tab = (r: Route, label: string, href: string) => (
    <a href={href} className={route === r ? "is-active" : undefined} aria-current={route === r ? "page" : undefined}>
      {label}
    </a>
  );

  return (
    <div className="theme-app app-shell">
      <a className="skip-link" href="#contenido">
        Saltar al contenido
      </a>
      <header className="app-bar">
        <a className="wordmark" href="#">
          <span className="wordmark-text">Apoyo al diagnóstico</span>
          <span className="sr-only"> — ir al inicio</span>
        </a>
        <nav className="header-nav app-tabs" aria-label="Principal">
          {tab("analisis", "Análisis", "#analisis")}
          {tab("acerca", "Documentación", "#acerca")}
        </nav>
        <div className="app-bar-actions">
          <a className="btn btn-outline btn-sm" href="#">
            Inicio
          </a>
          {route === "acerca" && (
            <a className="btn btn-primary btn-sm" href="#analisis">
              Analizar
            </a>
          )}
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

      <div className="dash-body">
        <Sidebar a={a} route={route} />
        <main id="contenido" tabIndex={-1} className={SUPPORTS_VT ? "dash-main" : "dash-main page-enter"} key={route}>
          <h1 className="sr-only">Sistema de apoyo al diagnóstico de melanoma</h1>
          {route === "acerca" ? (
            <About manifest={a.manifest} />
          ) : (
            <div className="stack">
              <VariableReference a={a} />
              <div className="canvas-panel no-print">
                <UploadPanel a={a} />
                <ProcessPanel a={a} />
              </div>
              {a.manifest && <Results a={a} />}
            </div>
          )}
          <footer className="site-footer">
            {a.manifest ? (
              <>
                Modelo {a.manifest.name} v{a.manifest.version} · MobileNetV3Large, 384 px · Datos: HAM10000 (Tschandl et al., 2018), CC BY-NC
                4.0 · Trabajo de grado, Pontificia Universidad Javeriana Cali.
              </>
            ) : (
              "Cargando la información del modelo…"
            )}
          </footer>
        </main>
      </div>
    </div>
  );
}
