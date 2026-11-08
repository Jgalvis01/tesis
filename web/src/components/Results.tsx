import { useEffect, useMemo, useState } from "react";
import { download, exportFileName, toCsv, toJson, type ExportItem } from "../lib/exporters";
import type { InputFile } from "../lib/files";
import { pct, plural } from "../lib/format";
import { decisionFor } from "../lib/postprocess";
import type { Analysis, ItemResult } from "../state/useAnalysis";
import { DetailDialog } from "./DetailDialog";
import { IconAlert, IconCheck, IconHelp, IconSort } from "./Icons";

const PAGE = 50;
type SortKey = "pMel" | "name" | "suspect" | "cls" | "low";

export interface Row {
  f: InputFile;
  r: ItemResult;
  suspect: boolean;
  pMel: number;
  /** Clasificación según la regla del modo activo (mel si p_cal[mel] ≥ t; si no, argmax de las otras 6). */
  cls: number;
  /** Clase con mayor probabilidad calibrada (se muestra en el detalle). */
  top: number;
}

export function Results({ a }: { a: Analysis }) {
  const m = a.manifest!;
  const t = m.thresholds[a.mode];
  const [sort, setSort] = useState<{ key: SortKey; dir: "asc" | "desc" }>({ key: "pMel", dir: "desc" });
  const [onlySuspect, setOnlySuspect] = useState(false);
  const [onlyLow, setOnlyLow] = useState(false);
  const [page, setPage] = useState(0);
  const [detail, setDetail] = useState<Row | null>(null);

  const rows: Row[] = useMemo(
    () =>
      a.accepted.flatMap((f) => {
        const r = a.results.get(f.id);
        if (!r) return [];
        const d = decisionFor(r.pCal, t, m.mel_index);
        return [{ f, r, suspect: d.melSuspected, pMel: d.pMel, cls: d.predIndex, top: r.argmaxIndex }];
      }),
    [a.accepted, a.results, t, m.mel_index],
  );

  const view = useMemo(() => {
    const filtered = rows.filter((x) => (!onlySuspect || x.suspect) && (!onlyLow || x.r.lowConfidence));
    const k = sort.key;
    const s = sort.dir === "asc" ? 1 : -1;
    const val = (x: Row): number | string =>
      k === "pMel" ? x.pMel : k === "name" ? x.f.relativePath.toLowerCase() : k === "suspect" ? Number(x.suspect) : k === "cls" ? m.classes[x.cls].name_es : Number(x.r.lowConfidence);
    return [...filtered].sort((p, q) => {
      const a1 = val(p);
      const b1 = val(q);
      const c = a1 < b1 ? -1 : a1 > b1 ? 1 : 0;
      return c * s || q.pMel - p.pMel;
    });
  }, [rows, onlySuspect, onlyLow, sort, m.classes]);

  const pages = Math.max(1, Math.ceil(view.length / PAGE));
  useEffect(() => setPage(0), [onlySuspect, onlyLow, sort, a.mode]);
  useEffect(() => {
    if (page >= pages) setPage(pages - 1);
  }, [page, pages]);
  const pageRows = view.slice(page * PAGE, page * PAGE + PAGE);

  const suspects = rows.filter((x) => x.suspect).length;
  const low = rows.filter((x) => x.r.lowConfidence).length;

  const exportItems = (): ExportItem[] =>
    view.map((x) => ({ name: x.f.name, relativePath: x.f.relativePath, probsRaw: x.r.probsRaw, pCal: x.r.pCal, lowConfidence: x.r.lowConfidence }));
  const doExport = (kind: "csv" | "json") => {
    const date = new Date();
    const ctx = { manifest: m, mode: a.mode, date };
    if (kind === "csv") download(toCsv(exportItems(), ctx), exportFileName(date, "csv"), "text/csv;charset=utf-8");
    else download(toJson(exportItems(), ctx), exportFileName(date, "json"), "application/json");
  };

  const sortBtn = (key: SortKey, label: string) => {
    const active = sort.key === key;
    return (
      <button
        type="button"
        className="sort-btn"
        onClick={() => setSort((s) => ({ key, dir: s.key === key && s.dir === "desc" ? "asc" : "desc" }))}
        aria-label={`Ordenar por ${label}`}
      >
        {label} <IconSort dir={active ? sort.dir : null} />
      </button>
    );
  };
  const ariaSort = (key: SortKey) => (sort.key === key ? (sort.dir === "asc" ? "ascending" : "descending") : "none");

  if (!rows.length) return null;

  return (
    <section className="card" aria-labelledby="res-titulo" data-testid="results">
      <h2 id="res-titulo" className="card-title">
        Resultados
      </h2>
      <p className="card-sub">
        Modo: <strong>{a.mode === "alta_sensibilidad" ? "Alta sensibilidad (cribado)" : "Equilibrado"}</strong> · umbral de melanoma{" "}
        {t.toLocaleString("es-CO")} · probabilidades calibradas · la clasificación sigue la regla del modo
      </p>

      <div className="stats" data-testid="stats">
        <div className="stat">
          <div className="stat-label">Imágenes analizadas</div>
          <div className="stat-value" data-testid="stat-total">{rows.length}</div>
        </div>
        <div className="stat stat-alert">
          <div className="stat-label">Con sospecha de melanoma</div>
          <div className="stat-value" data-testid="stat-suspect">{suspects}</div>
        </div>
        <div className="stat stat-warn">
          <div className="stat-label">Con baja confianza</div>
          <div className="stat-value" data-testid="stat-low">{low}</div>
        </div>
        <div className="stat">
          <div className="stat-label">Rechazadas</div>
          <div className="stat-value" data-testid="stat-rejected">{a.rejected.length}</div>
        </div>
      </div>

      <div className="toolbar no-print">
        <div className="filters" role="group" aria-label="Filtros">
          <label>
            <input type="checkbox" checked={onlySuspect} onChange={(e) => setOnlySuspect(e.target.checked)} data-testid="filter-suspect" />
            Solo sospechas
          </label>
          <label>
            <input type="checkbox" checked={onlyLow} onChange={(e) => setOnlyLow(e.target.checked)} data-testid="filter-low" />
            Solo baja confianza
          </label>
        </div>
        <div className="btn-row">
          <button type="button" className="btn" onClick={() => doExport("csv")} data-testid="export-csv">
            Exportar CSV
          </button>
          <button type="button" className="btn" onClick={() => doExport("json")} data-testid="export-json">
            Exportar JSON
          </button>
          <button type="button" className="btn" onClick={() => window.print()}>
            Imprimir
          </button>
        </div>
      </div>

      <div className="table-wrap no-print">
        <table className="results results-cards" data-testid="results-table">
          <caption className="sr-only">
            Resultados por imagen, {plural(view.length, "fila", "filas")}. Página {page + 1} de {pages}.
          </caption>
          <thead>
            <tr>
              <th scope="col">Imagen</th>
              <th scope="col" aria-sort={ariaSort("name")}>
                {sortBtn("name", "Archivo")}
              </th>
              <th scope="col" aria-sort={ariaSort("suspect")}>
                {sortBtn("suspect", "Sospecha de melanoma")}
              </th>
              <th scope="col" aria-sort={ariaSort("pMel")}>
                {sortBtn("pMel", "Prob. melanoma")}
              </th>
              <th scope="col" aria-sort={ariaSort("cls")}>
                {sortBtn("cls", "Clasificación")}
              </th>
              <th scope="col" aria-sort={ariaSort("low")}>
                {sortBtn("low", "Confianza")}
              </th>
            </tr>
          </thead>
          <tbody>
            {pageRows.length ? (
              pageRows.map((x) => <ResultRow key={x.f.id} x={x} a={a} onOpen={() => setDetail(x)} />)
            ) : (
              <tr>
                <td colSpan={6} className="empty">
                  Ninguna imagen cumple los filtros.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {pages > 1 && (
        <nav className="pager no-print" aria-label="Paginación">
          <span>
            Filas {page * PAGE + 1}–{Math.min(view.length, (page + 1) * PAGE)} de {view.length}
          </span>
          <div className="btn-row">
            <button type="button" className="btn" disabled={page === 0} onClick={() => setPage((p) => p - 1)}>
              Anterior
            </button>
            <button type="button" className="btn" disabled={page >= pages - 1} onClick={() => setPage((p) => p + 1)} data-testid="next-page">
              Siguiente
            </button>
          </div>
        </nav>
      )}

      {/* Versión para imprimir: todas las filas filtradas, sin paginación. */}
      <div className="print-only table-wrap">
        <table className="results">
          <thead>
            <tr>
              <th>Archivo</th>
              <th>Sospecha de melanoma</th>
              <th>Prob. melanoma</th>
              <th>Clasificación</th>
              <th>Confianza</th>
            </tr>
          </thead>
          <tbody>
            {view.map((x) => (
              <tr key={x.f.id}>
                <td>{x.f.relativePath}</td>
                <td>{x.suspect ? "Sí" : "No"}</td>
                <td>{pct(x.pMel)}</td>
                <td>{m.classes[x.cls].name_es}</td>
                <td>{x.r.lowConfidence ? "Baja" : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="small">
          Modelo {m.name} v{m.version} · {new Date().toLocaleString("es-CO")} · Herramienta de apoyo con fines de investigación; no reemplaza el
          diagnóstico de un dermatólogo.
        </p>
      </div>

      {detail && <DetailDialog row={detail} a={a} onClose={() => setDetail(null)} />}
    </section>
  );
}

function ResultRow({ x, a, onOpen }: { x: Row; a: Analysis; onOpen: () => void }) {
  const m = a.manifest!;
  return (
    <tr
      className={x.suspect ? "is-suspect" : undefined}
      data-testid="result-row"
      data-name={x.f.name}
      data-path={x.f.relativePath}
      data-suspect={x.suspect ? "si" : "no"}
      data-pmel={x.pMel}
      data-cls={m.classes[x.cls].code}
      data-top={m.classes[x.top].code}
      data-low={x.r.lowConfidence ? "si" : "no"}
      data-ms={Math.round(x.r.ms)}
    >
      <td className="cell-thumb">
        <img className="thumb" src={a.thumbUrl(x.f)} alt="" loading="lazy" decoding="async" width={56} height={56} />
      </td>
      <td className="file-cell">
        <button type="button" className="link-btn file-name" onClick={onOpen} aria-label={`Ver detalle de ${x.f.name}`}>
          {x.f.name}
        </button>
        {x.f.relativePath !== x.f.name && <div className="file-path col-path">{x.f.relativePath}</div>}
      </td>
      <td data-label="Sospecha de melanoma">
        {x.suspect ? (
          <span className="badge badge-alert">
            <IconAlert size={14} /> Sí
          </span>
        ) : (
          <span className="badge badge-ok">
            <IconCheck size={14} /> No
          </span>
        )}
      </td>
      <td className="num" data-label="Prob. melanoma">
        {pct(x.pMel)}
      </td>
      <td data-label="Clasificación" data-testid="cell-clasificacion">
        {m.classes[x.cls].name_es}
      </td>
      <td data-label="Confianza">
        {x.r.lowConfidence ? (
          <span className="badge badge-warn">
            <IconHelp size={14} /> Baja confianza
          </span>
        ) : (
          <span className="muted small">Normal</span>
        )}
      </td>
    </tr>
  );
}
