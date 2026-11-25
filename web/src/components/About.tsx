import { pct } from "../lib/format";
import type { ModelManifest, ModeTestMetrics } from "../lib/manifest";
import { modeText } from "./SidePanel";

const ROWS: Array<[keyof ModeTestMetrics, string]> = [
  ["macro_f1", "Macro-F1"],
  ["accuracy", "Accuracy"],
  ["mel_sensitivity", "Sensibilidad MEL"],
  ["mel_specificity", "Especificidad MEL"],
  ["mel_auc", "AUC MEL"],
];

function cell(m: ModeTestMetrics, k: keyof ModeTestMetrics) {
  const v = m[k] as number;
  const ci = m.ci95[k as string];
  return (
    <>
      <span className="num">{v.toFixed(3).replace(".", ",")}</span>
      {ci && <span className="muted small num"> [{ci[0].toFixed(3).replace(".", ",")}; {ci[1].toFixed(3).replace(".", ",")}]</span>}
    </>
  );
}

export function About({ manifest: m }: { manifest: ModelManifest | null }) {
  if (!m) return <p className="muted">Cargando…</p>;
  const tm = m.test_metrics;
  return (
    <article className="card about" aria-labelledby="acerca-titulo">
      <h2 id="acerca-titulo">Acerca del modelo</h2>
      <p>
        Prototipo de investigación del trabajo de grado (Pontificia Universidad Javeriana Cali). Clasifica imágenes dermatoscópicas en 7 clases y
        señala la sospecha de melanoma. Todo el procesamiento ocurre en este dispositivo: las imágenes no se envían a ningún servidor.
      </p>

      <h3>Arquitectura</h3>
      <ul>
        <li>
          MobileNetV3Large preentrenada en ImageNet, con cabezal GAP → Dropout 0,3 → Dense 256 (ReLU) → Dropout 0,2 → softmax de 7 clases; 3,24 M
          de parámetros; entrada de 384 × 384 px.
        </li>
        <li>
          Preprocesamiento idéntico al del entrenamiento: redimensionado con padding negro, filtro de mediana, eliminación de vello (black-hat e
          inpainting) y CLAHE sobre la luminancia (OpenCV {m.preprocessing.opencv_version}).
        </li>
        <li>
          Calibración por temperatura (T = {m.temperature.toFixed(4).replace(".", ",")}) ajustada en validación. Regla: melanoma si la probabilidad calibrada de
          melanoma alcanza el umbral del modo; si no, la clase más probable entre las otras seis.
        </li>
        <li>
          Modelo {m.name} v{m.version} (ONNX, float32), exportado del punto de control <code>last_model.keras</code> de la corrida{" "}
          <code>{m.origin.run}</code> (etiqueta <code>{m.origin.tag}</code>). SHA-256 del modelo: <code className="small">{m.sha256}</code>.
        </li>
      </ul>

      <h3>Datos</h3>
      <p>
        HAM10000: 10.015 imágenes dermatoscópicas de 7 tipos de lesión. Partición agrupada por lesión (todas las imágenes de una misma lesión
        quedan en el mismo conjunto): 7.153 de entrenamiento, 1.431 de validación y 1.431 de prueba.
      </p>

      <h3>Regla de selección</h3>
      <p>
        Entre MobileNetV3, EfficientNetV2-S y DenseNet121 (3 semillas cada una), se eligió la arquitectura con mayor Macro-F1 medio en
        validación, con un margen de empate basado en la variabilidad entre semillas y desempate por AUC de melanoma. Se despliega la semilla con
        el Macro-F1 mediano (semilla {m.origin.seed}). La temperatura y los umbrales se fijaron solo con validación, antes de abrir el conjunto de
        prueba.
      </p>

      <h3>Métricas en el conjunto de prueba</h3>
      <p className="small muted">
        n = {tm.n_test.toLocaleString("es-CO")} imágenes. Entre corchetes, IC 95 % por bootstrap ({tm.bootstrap.n_boot} remuestreos).
      </p>
      <div className="table-wrap">
        <table className="metrics-table">
          <thead>
            <tr>
              <th scope="col">Métrica</th>
              <th scope="col">Clase más probable</th>
              <th scope="col">Equilibrado (t = {m.thresholds.equilibrado})</th>
              <th scope="col">Alta sensibilidad (t = {m.thresholds.alta_sensibilidad})</th>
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

      <h3>Qué significa cada modo</h3>
      <ul>
        <li>
          <strong>{modeText(m, "alta_sensibilidad").title}</strong> (por defecto): {modeText(m, "alta_sensibilidad").text} Pensado para cribado,
          donde es peor dejar pasar un melanoma que revisar una falsa alarma.
        </li>
        <li>
          <strong>{modeText(m, "equilibrado").title}</strong>: {modeText(m, "equilibrado").text}
        </li>
        <li>
          <strong>Clasificación</strong>: la columna de resultados muestra la clase que da la regla del modo activo (melanoma si su probabilidad
          calibrada alcanza el umbral; si no, la más probable entre las otras seis). Es la misma regla con la que se calcularon las métricas de
          cada modo en la tabla anterior. La clase con mayor probabilidad aparece en el detalle de cada imagen.
        </li>
        <li>
          <strong>Baja confianza</strong>: la probabilidad calibrada más alta es menor que {pct(m.low_confidence_below, 0)}; el modelo no se
          inclina claramente por ninguna clase.
        </li>
      </ul>

      <h3>Limitaciones</h3>
      <ul>
        <li>
          <strong>Sin validación clínica.</strong> Es un prototipo de investigación y no reemplaza el diagnóstico de un dermatólogo.
        </li>
        <li>
          <strong>Solo imágenes dermatoscópicas.</strong> Con fotos de celular sin dermatoscopio los resultados no son fiables.
        </li>
        <li>
          <strong>Solo HAM10000:</strong> no hay validación externa con otros dermatoscopios, poblaciones o centros.
        </li>
        <li>
          <strong>Una sola partición agrupada:</strong> la variabilidad por partición no está medida.
        </li>
        <li>
          <strong>Pocas imágenes de prueba en algunas clases</strong> (dermatofibroma 17, lesión vascular 20, queratosis actínica 46): sus métricas
          son inestables, como muestran los intervalos de confianza.
        </li>
        <li>
          <strong>Caída de validación a prueba:</strong> la Macro-F1 baja 0,08–0,10 entre validación y prueba.
        </li>
        <li>
          <strong>Segundo uso del conjunto de prueba:</strong> ya se había abierto en una fase anterior, así que estas cifras no son una estimación
          totalmente ciega.
        </li>
        <li>
          <strong>Temperatura y umbrales fijados en validación:</strong> su comportamiento en prueba es una prueba de transferencia, no un ajuste.
        </li>
        <li>El tiempo de análisis depende del equipo y del navegador.</li>
      </ul>

      <h3>Cita del conjunto de datos</h3>
      <p>
        Tschandl, P., Rosendahl, C. y Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common
        pigmented skin lesions. <em>Scientific Data</em>, 5, 180161. https://doi.org/10.1038/sdata.2018.161. Licencia de los datos: CC BY-NC 4.0
        (uso no comercial).
      </p>
      <p>
        <a href="#analisis">Volver al análisis</a>
      </p>
    </article>
  );
}
