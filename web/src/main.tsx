import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

function App() {
  return <p>Interfaz en construcción (Fase 4).</p>;
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
