import { useEffect, useRef, useState } from "react";
import { pct } from "../lib/format";
import type { Analysis } from "../state/useAnalysis";
import { IconAlert, IconCheck, IconHelp } from "./Icons";
import type { Row } from "./Results";

export function DetailDialog({ row, a, onClose }: { row: Row; a: Analysis; onClose: () => void }) {
  const m = a.manifest!;
  const ref = useRef<HTMLDialogElement>(null);
  const [pre, setPre] = useState<{ url?: string; error?: string }>({});
  const t = m.thresholds[a.mode];

  useEffect(() => {
    const d = ref.current;
    if (d && !d.open) d.showModal();
    const onCancel = (e: Event) => {
      e.preventDefault();
      onClose();
    };
    d?.addEventListener("cancel", onCancel);
    return () => d?.removeEventListener("cancel", onCancel);
  }, [onClose]);

  useEffect(() => {
    let url: string | undefined;
    let alive = true;
    a.preview(row.f.file).then(
      (blob) => {
        url = URL.createObjectURL(blob);
        if (alive) setPre({ url });
        else URL.revokeObjectURL(url);
      },
      (e: Error) => alive && setPre({ error: e.message }),
    );
    return () => {
      alive = false;
      if (url) URL.revokeObjectURL(url);
    };
  }, [row.f.file, a]);

  const order = m.classes.map((c) => c.index).sort((i, j) => row.r.pCal[j] - row.r.pCal[i]);

  return (
    <dialog ref={ref} className="detail" aria-labelledby="detalle-titulo" data-testid="detail">
      <div className="detail-head">
        <div>
          <h2 id="detalle-titulo">{row.f.name}</h2>
          {row.f.relativePath !== row.f.name && <div className="file-path">{row.f.relativePath}</div>}
        </div>
        <button type="button" className="btn" onClick={onClose} autoFocus>
          Cerrar
        </button>
      </div>
      <div className="detail-body">
        <div>
          <div className="figures">
            <figure>
              <img src={a.thumbUrl(row.f)} alt={`Imagen original: ${row.f.name}`} />
              <figcaption>Original</figcaption>
            </figure>
            <figure>
              {pre.url ? (
                <img src={pre.url} alt="Imagen preprocesada (384 × 384, sin vello, CLAHE)" />
              ) : (
                <div className="placeholder" role="status">
                  {pre.error ? `No disponible: ${pre.error}` : "Generando…"}
                </div>
              )}
              <figcaption>Preprocesada (entrada del modelo)</figcaption>
            </figure>
          </div>
        </div>
        <div>
          <div className="detail-verdict">
            {row.suspect ? (
              <span className="badge badge-alert">
                <IconAlert size={14} /> Sospecha de melanoma: Sí
              </span>
            ) : (
              <span className="badge badge-ok">
                <IconCheck size={14} /> Sospecha de melanoma: No
              </span>
            )}
            {row.r.lowConfidence && (
              <span className="badge badge-warn">
                <IconHelp size={14} /> Baja confianza
              </span>
            )}
          </div>
          <dl className="detail-facts">
            <div>
              <dt>Clasificación ({a.mode === "alta_sensibilidad" ? "alta sensibilidad" : "equilibrado"})</dt>
              <dd data-testid="detail-clasificacion">{m.classes[row.cls].name_es}</dd>
            </div>
            <div>
              <dt>Clase con mayor probabilidad</dt>
              <dd data-testid="detail-top">
                {m.classes[row.top].name_es} <span className="muted">({pct(row.r.pCal[row.top])})</span>
              </dd>
            </div>
          </dl>
          <h3 className="small muted" style={{ marginBottom: 10 }}>
            Probabilidad calibrada por clase
          </h3>
          <ul className="bars">
            {order.map((i) => {
              const c = m.classes[i];
              const p = row.r.pCal[i];
              const isMel = i === m.mel_index;
              return (
                <li key={c.code} className={isMel ? "bar-mel" : undefined}>
                  <div className="bar-label">
                    <span>{c.name_es}</span>
                    <span className="num">{pct(p)}</span>
                  </div>
                  <div
                    className="bar-track"
                    role="img"
                    aria-label={`${c.name_es}: ${pct(p)}${isMel ? `; umbral activo ${pct(t, 0)}` : ""}`}
                  >
                    <div className="bar-fill" style={{ width: `${Math.max(0.5, 100 * p)}%` }} />
                    {isMel && <div className="bar-threshold" style={{ left: `${100 * t}%` }} />}
                  </div>
                  {isMel && (
                    <div className="bar-threshold-label">
                      La línea marca el umbral del modo activo ({pct(t, 0)}): por encima, se marca sospecha de melanoma.
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        </div>
      </div>
    </dialog>
  );
}
