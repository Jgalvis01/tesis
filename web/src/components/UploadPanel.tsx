import { useRef, useState, type DragEvent } from "react";
import { ACCEPT_ATTR, fromDataTransfer, fromFileList, MAX_IMAGES, REJECT_LABELS } from "../lib/files";
import { plural } from "../lib/format";
import type { Analysis } from "../state/useAnalysis";
import { IconAlert, IconUpload } from "./Icons";

export function UploadPanel({ a }: { a: Analysis }) {
  const single = useRef<HTMLInputElement>(null);
  const multi = useRef<HTMLInputElement>(null);
  const folder = useRef<HTMLInputElement>(null);
  const zip = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const busy = a.phase === "processing" || a.reading;

  const onDrop = async (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    if (busy) return;
    const { candidates, zips } = await fromDataTransfer(e.dataTransfer);
    if (candidates.length) a.addCandidates(candidates);
    if (zips.length) await a.addZips(zips);
  };

  const pick = (ref: React.RefObject<HTMLInputElement | null>) => () => ref.current?.click();

  return (
    <section className="canvas" aria-labelledby="carga-titulo">
      <div className="canvas-chips" aria-hidden="true">
        <div className="chip">
          <span className="chip-label">Imágenes válidas</span>
          <span className="chip-value">{a.accepted.length}</span>
        </div>
        <div className="chip">
          <span className="chip-label">Límite por carga</span>
          <span className="chip-value">{MAX_IMAGES} · 500 MB</span>
        </div>
      </div>
      <h2 id="carga-titulo" className="canvas-title">
        Carga de imágenes
      </h2>
      <p className="card-sub canvas-sub">Una imagen, varias, una carpeta con subcarpetas o un archivo ZIP (máximo {MAX_IMAGES} imágenes y 500 MB por carga).</p>

      <div
        className={`dropzone${over ? " is-over" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          if (!busy) setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={onDrop}
        data-testid="dropzone"
      >
        <div className="dropzone-icon">
          <IconUpload />
        </div>
        <h3>Arrastre aquí imágenes, carpetas o un ZIP</h3>
        <p>Formatos admitidos: JPG, PNG, BMP y WebP.</p>
        <div className="btn-row">
          <button type="button" className="btn btn-primary" onClick={pick(single)} disabled={busy}>
            Seleccionar imagen
          </button>
          <button type="button" className="btn" onClick={pick(multi)} disabled={busy}>
            Seleccionar varias
          </button>
          <button type="button" className="btn" onClick={pick(folder)} disabled={busy}>
            Seleccionar carpeta
          </button>
          <button type="button" className="btn" onClick={pick(zip)} disabled={busy}>
            Cargar ZIP
          </button>
        </div>
        <div className="notice" role="note">
          <IconAlert size={18} />
          <span>
            <strong>Solo imágenes dermatoscópicas.</strong> El modelo se entrenó con imágenes tomadas con dermatoscopio (HAM10000). Con fotos de
            celular sin dermatoscopio los resultados no son fiables.
          </span>
        </div>
      </div>

      <input
        ref={single}
        type="file"
        accept={ACCEPT_ATTR}
        hidden
        aria-label="Seleccionar imagen"
        data-testid="input-single"
        onChange={(e) => {
          if (e.target.files) a.addCandidates(fromFileList(e.target.files, "archivo"));
          e.target.value = "";
        }}
      />
      <input
        ref={multi}
        type="file"
        accept={ACCEPT_ATTR}
        multiple
        hidden
        aria-label="Seleccionar varias imágenes"
        data-testid="input-multi"
        onChange={(e) => {
          if (e.target.files) a.addCandidates(fromFileList(e.target.files, "archivo"));
          e.target.value = "";
        }}
      />
      <input
        ref={folder}
        type="file"
        hidden
        multiple
        aria-label="Seleccionar carpeta"
        data-testid="input-folder"
        {...({ webkitdirectory: "", directory: "" } as Record<string, string>)}
        onChange={(e) => {
          if (e.target.files) a.addCandidates(fromFileList(e.target.files, "carpeta"));
          e.target.value = "";
        }}
      />
      <input
        ref={zip}
        type="file"
        accept=".zip,application/zip"
        multiple
        hidden
        aria-label="Cargar ZIP"
        data-testid="input-zip"
        onChange={async (e) => {
          const files = e.target.files ? Array.from(e.target.files) : [];
          e.target.value = "";
          if (files.length) await a.addZips(files);
        }}
      />

      {a.reading && (
        <p className="model-status" role="status" style={{ marginTop: 12 }}>
          <span className="dot busy" /> Leyendo el ZIP…
        </p>
      )}
      {a.notice && (
        <div className="notice notice-error" role="alert">
          <IconAlert size={18} />
          <span>{a.notice}</span>
        </div>
      )}

      {a.phase !== "idle" && <LoadSummary a={a} />}
    </section>
  );
}

function LoadSummary({ a }: { a: Analysis }) {
  const n = a.accepted.length;
  const m = a.rejected.length;
  return (
    <div className="load-summary" data-testid="load-summary" aria-live="polite">
      <div className="load-summary-counts">
        <span>
          <strong data-testid="count-valid">{n}</strong> {n === 1 ? "imagen válida" : "imágenes válidas"}
        </span>
        <span>
          <strong data-testid="count-rejected">{m}</strong> {m === 1 ? "rechazada" : "rechazadas"}
        </span>
      </div>
      {m > 0 && (
        <details className="rejected">
          <summary>Ver {plural(m, "archivo rechazado", "archivos rechazados")} y el motivo</summary>
          <ul data-testid="rejected-list">
            {a.rejected.map((r, i) => (
              <li key={`${r.relativePath}-${i}`}>
                {r.relativePath} <span>— {REJECT_LABELS[r.reason]}{r.detail ? `: ${r.detail}` : ""}</span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}
