import { useEffect, useState } from "react";
import { pct } from "../lib/format";
import type { ModelManifest, ModeTestMetrics } from "../lib/manifest";
import { IconDoc, IconFlask, IconLayers, IconShield, IconTable, IconUpload } from "./Icons";
import { modeText } from "./SidePanel";

const REPO = "https://github.com/Jgalvis01/tesis";
const REPO_WEB = `${REPO}/tree/app-web/web`;

const num = (v: number, d = 3) => v.toFixed(d).replace(".", ",");

const ROWS: Array<[keyof ModeTestMetrics, string]> = [
  ["macro_f1", "Macro-F1"],
  ["accuracy", "Exactitud"],
  ["mel_sensitivity", "Sensibilidad de melanoma"],
  ["mel_specificity", "Especificidad de melanoma"],
  ["mel_auc", "AUC de melanoma"],
];

function cell(m: ModeTestMetrics, k: keyof ModeTestMetrics) {
  const v = m[k] as number;
  const ci = m.ci95[k as string];
  return (
    <>
      <span className="num">{num(v)}</span>
      {ci && (
        <span className="muted small num">
          {" "}
          [{num(ci[0])}; {num(ci[1])}]
        </span>
      )}
    </>
  );
}

const SECCIONES = [
  { id: "doc-que-es", t: "Qué es" },
  { id: "doc-uso", t: "Cómo usarlo" },
  { id: "doc-glosario", t: "Glosario" },
  { id: "acerca-titulo", t: "Acerca del modelo" },
  { id: "doc-externa", t: "Validación externa" },
  { id: "doc-limitaciones", t: "Limitaciones" },
  { id: "doc-codigo", t: "Código fuente" },
  { id: "doc-fuentes", t: "Fuentes" },
];

const GLOSARIO: Array<[string, string]> = [
  ["Imagen dermatoscópica", "Fotografía de la piel tomada con un dermatoscopio, que aumenta y elimina reflejos de la superficie. Es el único tipo de imagen para el que se entrenó el modelo."],
  ["Clases (7)", "akiec: queratosis actínica / carcinoma intraepidérmico; bcc: carcinoma basocelular; bkl: lesión queratósica benigna; df: dermatofibroma; mel: melanoma; nv: nevo melanocítico; vasc: lesión vascular."],
  ["Probabilidad calibrada", "Salida del modelo para cada clase después del escalado de temperatura. Las siete suman 100 %. Expresa la confianza del modelo, no el riesgo clínico de la lesión."],
  ["Escalado de temperatura (T)", "Ajuste posterior al entrenamiento que divide los logits entre T antes del softmax para que las probabilidades reflejen mejor la frecuencia real de aciertos. No cambia el orden de las clases."],
  ["Umbral de melanoma (t)", "Valor de probabilidad calibrada de melanoma a partir del cual la imagen se marca con sospecha: 0,11 en alta sensibilidad y 0,20 en equilibrado."],
  ["Sospecha de melanoma", "Alerta que aparece cuando la probabilidad calibrada de melanoma alcanza el umbral del modo activo."],
  ["Clasificación (por regla)", "Melanoma si hay sospecha; si no, la clase más probable entre las otras seis. Es la columna «Clasificación» de los resultados."],
  ["Clase con mayor probabilidad", "La clase con la probabilidad calibrada más alta, sin aplicar umbral. Puede diferir de la clasificación por regla."],
  ["Baja confianza", "Aviso heurístico que aparece cuando ninguna clase alcanza 0,40. Es independiente de la sospecha de melanoma."],
  ["Sensibilidad", "Proporción de melanomas que el modelo detecta. Una sensibilidad alta deja pasar menos melanomas."],
  ["Especificidad", "Proporción de imágenes sin melanoma que el modelo no marca como melanoma. Una especificidad baja produce más falsas alarmas."],
  ["Exactitud", "Proporción de imágenes cuya clase asignada coincide con la real. Con clases desbalanceadas favorece a la clase mayoritaria (nevo)."],
  ["Exactitud balanceada", "Promedio de la sensibilidad de las siete clases; pondera igual a cada clase."],
  ["Macro-F1", "Promedio del F1 de las siete clases. El F1 combina precisión y sensibilidad de una clase."],
  ["AUC", "Área bajo la curva ROC de melanoma frente al resto: capacidad del modelo para ordenar las imágenes con melanoma por encima de las demás, sin depender del umbral."],
  ["Partición por lesión", "División de los datos en la que todas las imágenes de una misma lesión quedan en el mismo subconjunto (entrenamiento, validación o prueba), para que el modelo no se evalúe con lesiones que ya vio."],
  ["Preprocesamiento", "Redimensionado a 384 × 384 px con relleno, filtro de mediana, eliminación de vello (transformación black-hat e inpainting de Telea) y CLAHE sobre la luminancia. Se aplica igual en el entrenamiento y en el navegador."],
  ["ONNX y WebAssembly", "ONNX es el formato de intercambio en que se exportó el modelo; ONNX Runtime Web lo ejecuta en el navegador con WebAssembly (WASM), sin servidor."],
];

const FUENTES: Array<{ ref: string; url: string }> = [
  {
    ref: "Tschandl, P., Rosendahl, C. y Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Scientific Data, 5, 180161.",
    url: "https://doi.org/10.1038/sdata.2018.161",
  },
  { ref: "Tschandl, P. (2018). The HAM10000 dataset [conjunto de datos], versión 4.0. Harvard Dataverse.", url: "https://doi.org/10.7910/DVN/DBW86T" },
  {
    ref: "Codella, N. et al. (2019). Skin lesion analysis toward melanoma detection 2018: A challenge hosted by the International Skin Imaging Collaboration (ISIC). arXiv:1902.03368.",
    url: "https://arxiv.org/abs/1902.03368",
  },
  { ref: "ISIC Challenge Datasets, 2018 Task 3 (imágenes y etiquetas oficiales de prueba).", url: "https://challenge.isic-archive.com/data/" },
  { ref: "Howard, A. et al. (2019). Searching for MobileNetV3. Proceedings of ICCV 2019. arXiv:1905.02244.", url: "https://arxiv.org/abs/1905.02244" },
  { ref: "Guo, C., Pleiss, G., Sun, Y. y Weinberger, K. Q. (2017). On calibration of modern neural networks. Proceedings of ICML 2017. arXiv:1706.04599.", url: "https://arxiv.org/abs/1706.04599" },
  {
    ref: "Esteva, A. et al. (2017). Dermatologist-level classification of skin cancer with deep neural networks. Nature, 542, 115–118.",
    url: "https://doi.org/10.1038/nature21056",
  },
  {
    ref: "Lee, T. et al. (1997). DullRazor: A software approach to hair removal from images. Computers in Biology and Medicine, 27(6), 533–543.",
    url: "https://doi.org/10.1016/S0010-4825(97)00020-6",
  },
  {
    ref: "Telea, A. (2004). An image inpainting technique based on the fast marching method. Journal of Graphics Tools, 9(1), 23–34.",
    url: "https://doi.org/10.1080/10867651.2004.10487596",
  },
  { ref: "Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. En Graphics Gems IV (pp. 474–485). Academic Press.", url: "https://doi.org/10.1016/B978-0-12-336156-1.50061-6" },
  { ref: "ONNX Runtime Web: documentación oficial.", url: "https://onnxruntime.ai/docs/tutorials/web/" },
  { ref: "OpenCV.js: documentación oficial.", url: "https://docs.opencv.org/4.x/d5/d10/tutorial_js_root.html" },
];

const CODIGO: Array<[string, string]> = [
  ["preprocessing/", "Cadena de preprocesamiento (OpenCV) y configuración pipeline_config_384.yaml."],
  ["training/", "Particiones, recetas de entrenamiento, suites de experimentos, selección preregistrada y exportación a ONNX."],
  ["web/", "Este aplicativo: React + Vite, OpenCV.js y ONNX Runtime Web; pruebas E2E, de paridad, de rendimiento y de accesibilidad."],
  ["docs/resultados/", "Informes de resultados, preregistro y pruebas del aplicativo."],
];

export function Docs({ manifest: m }: { manifest: ModelManifest | null }) {
  const [active, setActive] = useState(SECCIONES[0].id);
  
  useEffect(() => {
    if (!("IntersectionObserver" in window)) return;
    const io = new IntersectionObserver(
      (en) => {
        const v = en.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)[0];
        if (v) setActive(v.target.id);
      },
      { rootMargin: "-80px 0px -65% 0px" },
    );
    SECCIONES.forEach((s) => {
      const el = document.getElementById(s.id);
      if (el) io.observe(el);
    });
    return () => io.disconnect();
  }, [m]);

  const go = (id: string) => document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
  const tm = m?.test_metrics;

  return (
    <div className="landing docs">
      <a className="skip-link" href="#contenido">
        Saltar al contenido
      </a>
      <header className="land-nav">
        <a className="land-brand" href="#">
          <span className="brand-dot" aria-hidden="true" />
          Apoyo al diagnóstico
        </a>
        <nav aria-label="Principal" className="land-links">
          <a href="#">Inicio</a>
          <a href="#analisis">Análisis</a>
          <a href="#acerca" aria-current="page" className="is-active">
            Documentación
          </a>
        </nav>
        <a className="btn btn-primary btn-sm" href="#analisis">
          Analizar
        </a>
      </header>

      <div className="docs-hero">
        <p className="eyebrow">Documentación</p>
        <h1>Cómo funciona el sistema</h1>
        <p>Terminología, modelo, resultados, código fuente y fuentes del prototipo de apoyo al diagnóstico de melanoma.</p>
      </div>

      <div className="docs-layout">
        <nav className="docs-toc" aria-label="Contenido de la documentación">
          <p className="docs-toc-title">En esta página</p>
          <ul>
            {SECCIONES.map((s) => (
              <li key={s.id}>
                <button type="button" className={active === s.id ? "is-active" : undefined} aria-current={active === s.id ? "true" : undefined} onClick={() => go(s.id)}>
                  {s.t}
                </button>
              </li>
            ))}
          </ul>
          <a className="docs-repo-btn" href={REPO_WEB} target="_blank" rel="noopener noreferrer">
            <IconDoc size={16} /> Ver el código en GitHub
          </a>
        </nav>

        <main id="contenido" tabIndex={-1} className="docs-main">
          <section className="docs-card" aria-labelledby="doc-que-es">
            <h2 id="doc-que-es">Qué es</h2>
            <p>
              Prototipo de investigación del trabajo de grado «Sistema de apoyo al diagnóstico de melanoma mediante aprendizaje profundo e integración
              en aplicativo web» (Ingeniería de Sistemas y Computación, Pontificia Universidad Javeriana Cali). Clasifica imágenes dermatoscópicas en
              siete clases y señala la sospecha de melanoma.
            </p>
            <p className="docs-note">
              <IconShield size={16} /> Todo el procesamiento ocurre en el navegador de este dispositivo: las imágenes no se envían a ningún servidor.
              No reemplaza el diagnóstico de un dermatólogo.
            </p>
          </section>

          <section className="docs-card" aria-labelledby="doc-uso">
            <h2 id="doc-uso">Cómo usarlo</h2>
            <ol className="docs-steps">
              <li>
                <span className="step-icon">
                  <IconUpload size={18} />
                </span>
                <div>
                  <strong>Cargue las imágenes.</strong> En <a href="#analisis">Análisis</a>, seleccione una imagen, varias, una carpeta o un ZIP (JPG,
                  PNG, BMP o WebP; hasta 500 imágenes y 500 MB por carga).
                </div>
              </li>
              <li>
                <span className="step-icon">
                  <IconLayers size={18} />
                </span>
                <div>
                  <strong>Elija el modo y analice.</strong> Alta sensibilidad (por defecto) para cribado o equilibrado para menos falsas alarmas.
                  Cambiar de modo recalcula las decisiones sin volver a analizar.
                </div>
              </li>
              <li>
                <span className="step-icon">
                  <IconTable size={18} />
                </span>
                <div>
                  <strong>Revise y exporte.</strong> La tabla muestra sospecha, probabilidad calibrada de melanoma, clasificación y confianza; el
                  detalle de cada imagen muestra la imagen preprocesada y las siete probabilidades. Los resultados se exportan a CSV o JSON.
                </div>
              </li>
            </ol>
          </section>

          <section className="docs-card" aria-labelledby="doc-glosario">
            <h2 id="doc-glosario">Glosario</h2>
            <dl className="docs-glossary">
              {GLOSARIO.map(([t, d]) => (
                <div key={t}>
                  <dt>{t}</dt>
                  <dd>{d}</dd>
                </div>
              ))}
            </dl>
          </section>

          {m && tm ? (
            <section className="docs-card about" aria-labelledby="acerca-titulo">
              <h2 id="acerca-titulo">Acerca del modelo</h2>
              <h3>Arquitectura</h3>
              <ul>
                <li>
                  MobileNetV3Large preentrenada en ImageNet, con cabezal GAP → Dropout 0,3 → Dense 256 (ReLU) → Dropout 0,2 → softmax de 7 clases;
                  3,24 M de parámetros; entrada de 384 × 384 px.
                </li>
                <li>
                  Preprocesamiento idéntico al del entrenamiento (OpenCV {m.preprocessing.opencv_version}): redimensionado con relleno negro, filtro de
                  mediana, eliminación de vello y CLAHE sobre la luminancia.
                </li>
                <li>
                  Calibración por temperatura (T = {num(m.temperature, 4)}) ajustada en validación. Regla: melanoma si la probabilidad calibrada de
                  melanoma alcanza el umbral del modo; si no, la clase más probable entre las otras seis.
                </li>
                <li>
                  Modelo {m.name} v{m.version} (ONNX, float32), exportado de <code>last_model.keras</code> de la corrida <code>{m.origin.run}</code>{" "}
                  (etiqueta <code>{m.origin.tag}</code>). SHA-256: <code className="small">{m.sha256}</code>.
                </li>
              </ul>

              <h3>Datos</h3>
              <p>
                HAM10000 (versión 4.0): 10.015 imágenes dermatoscópicas de 7 clases. Partición agrupada por lesión: 7.153 imágenes de entrenamiento,
                1.431 de validación y 1.431 de prueba.
              </p>

              <h3>Regla de selección</h3>
              <p>
                Entre MobileNetV3Large, EfficientNetV2-S y DenseNet121 (3 semillas cada una) se eligió la arquitectura con mayor Macro-F1 medio en
                validación, con un margen de empate basado en la variabilidad entre semillas y desempate por AUC de melanoma. Se despliega la semilla
                con el Macro-F1 mediano (semilla {m.origin.seed}). La temperatura y los umbrales se fijaron solo con validación.
              </p>

              <h3>Métricas en la prueba de HAM10000</h3>
              <p className="small muted">
                n = {tm.n_test.toLocaleString("es-CO")} imágenes. Entre corchetes, intervalo de confianza del 95 % por bootstrap ({tm.bootstrap.n_boot}{" "}
                remuestreos).
              </p>
              <div className="table-wrap">
                <table className="metrics-table">
                  <thead>
                    <tr>
                      <th scope="col">Métrica</th>
                      <th scope="col">Clase más probable</th>
                      <th scope="col">Equilibrado (t = {num(m.thresholds.equilibrado, 2)})</th>
                      <th scope="col">Alta sensibilidad (t = {num(m.thresholds.alta_sensibilidad, 2)})</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ROWS.map(([k, label]) => (
                      <tr key={k}>
                        <th scope="row">{label}</th>
                        <td>{cell(tm.argmax, k)}</td>
                        <td>{cell(tm.equilibrado, k)}</td>
                        <td>{cell(tm.alta_sensibilidad, k)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <h3>Modos de decisión</h3>
              <ul>
                <li>
                  <strong>{modeText(m, "alta_sensibilidad").title}</strong> (por defecto): {modeText(m, "alta_sensibilidad").text}
                </li>
                <li>
                  <strong>{modeText(m, "equilibrado").title}</strong>: {modeText(m, "equilibrado").text}
                </li>
                <li>
                  <strong>Baja confianza</strong>: la probabilidad calibrada más alta es menor que {pct(m.low_confidence_below, 0)}.
                </li>
              </ul>
            </section>
          ) : (
            <section className="docs-card">
              <p className="muted">Cargando la información del modelo…</p>
            </section>
          )}

          <section className="docs-card" aria-labelledby="doc-externa">
            <h2 id="doc-externa">Validación externa en ISIC 2018</h2>
            <p>
              El modelo, sin reajuste de temperatura ni umbrales, se evaluó con el conjunto oficial de prueba de ISIC 2018 Task 3 (1.512 imágenes),
              procesado en este mismo aplicativo y exportado a CSV. Las 1.512 imágenes se analizaron sin rechazos.
            </p>
            <div className="table-wrap">
              <table className="metrics-table">
                <thead>
                  <tr>
                    <th scope="col">Modo</th>
                    <th scope="col">Exactitud</th>
                    <th scope="col">Macro-F1</th>
                    <th scope="col">Sensibilidad de melanoma</th>
                    <th scope="col">Especificidad de melanoma</th>
                    <th scope="col">AUC de melanoma</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <th scope="row">Equilibrado</th>
                    <td className="num">75,6 %</td>
                    <td className="num">0,664</td>
                    <td className="num">74,9 %</td>
                    <td className="num">87,7 %</td>
                    <td className="num">0,908</td>
                  </tr>
                  <tr>
                    <th scope="row">Alta sensibilidad</th>
                    <td className="num">70,8 %</td>
                    <td className="num">0,637</td>
                    <td className="num">87,1 %</td>
                    <td className="num">79,3 %</td>
                    <td className="num">0,908</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>

          <section className="docs-card" aria-labelledby="doc-limitaciones">
            <h2 id="doc-limitaciones">Limitaciones</h2>
            <ul>
              <li>
                <strong>Sin validación clínica.</strong> Es un prototipo de investigación evaluado de forma retrospectiva.
              </li>
              <li>
                <strong>Solo imágenes dermatoscópicas.</strong> Con fotos de celular sin dermatoscopio los resultados no son fiables.
              </li>
              <li>
                <strong>Validación externa limitada:</strong> ISIC 2018 comparte centros con HAM10000 (solo 316 de sus 1.512 imágenes son de fuentes
                externas); no se probó con otros dermatoscopios, poblaciones o fototipos.
              </li>
              <li>
                <strong>Una sola partición agrupada:</strong> la variabilidad por partición no está medida.
              </li>
              <li>
                <strong>Pocas imágenes de prueba en algunas clases</strong> (dermatofibroma 17, lesión vascular 20, queratosis actínica 46): sus
                métricas son inestables, como muestran los intervalos de confianza.
              </li>
              <li>
                <strong>Caída de validación a prueba:</strong> la Macro-F1 baja 0,08–0,10 entre validación y prueba.
              </li>
              <li>
                <strong>Segundo uso del conjunto de prueba:</strong> ya se había abierto en una fase anterior, así que las cifras no son una estimación
                totalmente ciega.
              </li>
              <li>El tiempo de análisis depende del equipo y del navegador.</li>
            </ul>
          </section>

          <section className="docs-card" aria-labelledby="doc-codigo">
            <h2 id="doc-codigo">Código fuente</h2>
            <p>
              El código del preprocesamiento, el entrenamiento, la evaluación y este aplicativo está en el repositorio{" "}
              <a href={REPO} target="_blank" rel="noopener noreferrer">
                github.com/Jgalvis01/tesis
              </a>
              . El aplicativo publicado corresponde a la rama <code>app-web</code>.
            </p>
            <dl className="docs-code">
              {CODIGO.map(([d, t]) => (
                <div key={d}>
                  <dt>
                    <a href={`${REPO}/tree/app-web/${d}`} target="_blank" rel="noopener noreferrer">
                      <code>{d}</code>
                    </a>
                  </dt>
                  <dd>{t}</dd>
                </div>
              ))}
            </dl>
            <p className="docs-note">
              <IconFlask size={16} /> El repositorio no incluye las imágenes de HAM10000 ni de ISIC: se descargan de sus fuentes oficiales por su
              licencia CC BY-NC.
            </p>
          </section>

          <section className="docs-card" aria-labelledby="doc-fuentes">
            <h2 id="doc-fuentes">Fuentes</h2>
            <ol className="docs-refs">
              {FUENTES.map((f) => (
                <li key={f.url}>
                  {f.ref}{" "}
                  <a href={f.url} target="_blank" rel="noopener noreferrer">
                    {f.url.replace(/^https:\/\//, "")}
                  </a>
                </li>
              ))}
            </ol>
          </section>
        </main>
      </div>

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
