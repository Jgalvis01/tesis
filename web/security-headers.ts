// Cabeceras de seguridad de la Adenda v8.0 §5.4. Fuente única para `vite preview` y para la prueba que
// comprueba que `vercel.json` declara las mismas.

/** Aislamiento de origen: necesario para `crossOriginIsolated` (hilos de WASM). */
export const ISOLATION_HEADERS: Record<string, string> = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export const CSP =
  "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; " +
  "img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; connect-src 'self'";

export const SECURITY_HEADERS: Record<string, string> = {
  ...ISOLATION_HEADERS,
  "Content-Security-Policy": CSP,
  "X-Content-Type-Options": "nosniff",
  "Referrer-Policy": "no-referrer",
  "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
};
