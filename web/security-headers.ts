// Cabeceras de seguridad de la Adenda v8.0 §5.4 y decisión de la PARADA 3 (CSP, opción A).
// Fuente única para `vite preview` (vite.config.ts) y para la prueba que comprueba que `vercel.json`
// declara exactamente las mismas.

/** Aislamiento de origen: necesario para `crossOriginIsolated` (hilos de WASM). */
export const ISOLATION_HEADERS: Record<string, string> = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

/** CSP estricta de §5.4 para todo el sitio. */
export const CSP =
  "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; " +
  "img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; connect-src 'self'";

/**
 * CSP solo para el script del worker de inferencia. OpenCV.js (embind) genera código con `new Function`, que
 * `'wasm-unsafe-eval'` no cubre. El permiso se limita al worker: no tiene DOM, no se conecta fuera del sitio
 * (`connect-src 'self'`) y solo procesa archivos locales del usuario.
 */
export const WORKER_CSP = "default-src 'self'; script-src 'self' 'wasm-unsafe-eval' 'unsafe-eval'; connect-src 'self'; worker-src 'self' blob:";

export const SECURITY_HEADERS: Record<string, string> = {
  ...ISOLATION_HEADERS,
  "Content-Security-Policy": CSP,
  "X-Content-Type-Options": "nosniff",
  "Referrer-Policy": "no-referrer",
  "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
};

export const WORKER_HEADERS: Record<string, string> = { ...SECURITY_HEADERS, "Content-Security-Policy": WORKER_CSP };

/** Ruta del worker en el build (`dist/assets/inference.worker-<hash>.js`). */
export const WORKER_PATH = /^\/assets\/inference\.worker-[\w-]+\.js$/;
