# App web: apoyo al diagnóstico de melanoma

Sitio estático (React + TypeScript + Vite) que ejecuta en el navegador el modelo desplegable de la tesis (MobileNetV3Large, 384 px, ONNX) con el mismo preprocesamiento que el entrenamiento (OpenCV.js 5.0). Las imágenes no salen del dispositivo. La documentación completa está en [`docs/app_web.md`](../docs/app_web.md).

## Requisitos

- Node.js 20 o superior y npm.
- Para las pruebas de paridad, la decisión E2E frente a Python y el rendimiento: datos locales que no se versionan (ver más abajo).

## Instalación y comandos

```bash
cd web
npm ci                  # instala dependencias y copia onnxruntime-web y OpenCV.js a public/vendor/
npm run dev             # servidor de desarrollo en http://localhost:5173
npm test                # pruebas unitarias (Vitest)
npm run build           # comprobación de tipos + build de producción en dist/
npm run preview         # sirve dist/ en http://localhost:4173 con las cabeceras de producción

npx playwright install chromium firefox    # una vez, para las pruebas con navegador
npm run test:parity     # paridad JS ↔ Python (necesita web/tests/fixtures/)
npm run test:e2e        # E2E en Chromium y Firefox (hace el build)
npm run test:a11y       # accesibilidad con axe (hace el build)
npm run test:perf       # tiempo por imagen y memoria (hace el build; necesita HAM10000 crudo)
```

## Estructura

```text
web/
├── public/models/          # mobilenetv3_seed44_384.onnx + model_manifest.json (versionados)
├── public/vendor/          # copiado desde node_modules (no versionado)
├── src/lib/                # núcleo sin React: preprocess, decode, model, worker, postprocess, files, zip, exporters
├── src/components/         # interfaz
├── src/styles/             # tokens.css (diseño) y app.css
├── tests/                  # Playwright: parity, e2e, a11y, perf; assets/ (imágenes sintéticas)
├── security-headers.ts     # cabeceras de seguridad (fuente única para preview y vercel.json)
└── vercel.json             # cabeceras y caché en Vercel
```

## Datos locales (no se versionan)

- `web/tests/fixtures/`: 120 fixtures de paridad derivados de HAM10000 (licencia CC BY-NC). Se generan con `python training/scripts/make_parity_fixtures.py`.
- `preprocessing/data/raw/ham10000/`: HAM10000 crudo (Kaggle «Skin Cancer MNIST: HAM10000» o Harvard Dataverse), para `test:perf`.
- `local_assets/mobilenetv3_seed44_384_DESPLEGABLE.keras`: solo para volver a exportar el ONNX (`training/scripts/export_web_model.py`).

Las pruebas que necesitan estos datos se saltan si no están.

## Despliegue

En Vercel, con **Root Directory: `web`**. Pasos y comprobaciones en [`docs/app_web.md`](../docs/app_web.md) §Despliegue en Vercel.
