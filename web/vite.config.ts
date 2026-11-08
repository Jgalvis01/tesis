import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { ISOLATION_HEADERS, SECURITY_HEADERS } from "./security-headers.ts";

export default defineConfig({
  plugins: [react()],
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
