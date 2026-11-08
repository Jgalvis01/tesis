import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import { ISOLATION_HEADERS, SECURITY_HEADERS, WORKER_CSP, WORKER_PATH } from "./security-headers.ts";

/** En `vite preview`, el script del worker recibe su CSP propia (PARADA 3, opción A), igual que en Vercel. */
function workerCsp(): Plugin {
  return {
    name: "worker-csp",
    configurePreviewServer(server) {
      server.middlewares.use((req, res, next) => {
        const path = (req.url ?? "").split("?")[0];
        if (WORKER_PATH.test(path)) {
          const set = res.setHeader.bind(res);
          res.setHeader = (name: string, value: number | string | readonly string[]) =>
            set(name, name.toLowerCase() === "content-security-policy" ? WORKER_CSP : value);
          set("Content-Security-Policy", WORKER_CSP);
        }
        next();
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), workerCsp()],
  // Worker de inferencia como módulo ES (Vite lo sirve así en desarrollo). OpenCV.js y onnxruntime-web se cargan
  // con import() dinámico desde /vendor/.
  worker: { format: "es" },
  build: {
    target: "es2022",
    sourcemap: false,
    chunkSizeWarningLimit: 1024,
  },
  // En desarrollo solo se aplica el aislamiento de origen: la CSP estricta bloquearía el preámbulo inline de
  // React Refresh. `preview` aplica todas las cabeceras de §5.4, igual que Vercel.
  server: { headers: ISOLATION_HEADERS },
  preview: { headers: SECURITY_HEADERS },
});
