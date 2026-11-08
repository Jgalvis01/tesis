// Normaliza todas las entradas (archivo, varios, carpeta, arrastrar y soltar, ZIP) a una lista común y
// lista los rechazados con su motivo. Sin dependencias de React.

export type Origin = "archivo" | "carpeta" | "zip";

export interface InputFile {
  id: string;
  name: string;
  relativePath: string;
  origin: Origin;
  file: File;
}

export type RejectReason =
  | "extension"
  | "decode"
  | "process"
  | "empty"
  | "duplicate"
  | "invalid-path"
  | "nested-zip"
  | "limit"
  | "zip";

export const REJECT_LABELS: Record<RejectReason, string> = {
  extension: "Extensión no admitida",
  decode: "No se pudo decodificar",
  process: "No se pudo procesar",
  empty: "Archivo vacío",
  duplicate: "Duplicado",
  "invalid-path": "Ruta no válida",
  "nested-zip": "ZIP anidado (no se procesa)",
  limit: "Supera el límite de la carga",
  zip: "ZIP no válido",
};

export interface Rejected {
  name: string;
  relativePath: string;
  origin: Origin;
  reason: RejectReason;
  detail?: string;
}

export const ACCEPTED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"] as const;
export const ACCEPT_ATTR = ACCEPTED_EXTENSIONS.join(",");
export const MAX_IMAGES = 500;
export const MAX_TOTAL_BYTES = 500 * 1024 * 1024;

export interface Candidate {
  file: File;
  relativePath: string;
  origin: Origin;
}

export function normalizePath(p: string): string {
  return p.replace(/\\/g, "/").replace(/^\/+/, "");
}

export function baseName(p: string): string {
  const parts = normalizePath(p).split("/");
  return parts[parts.length - 1] ?? p;
}

export function extensionOf(p: string): string {
  const b = baseName(p);
  const i = b.lastIndexOf(".");
  return i > 0 ? b.slice(i).toLowerCase() : "";
}

/** Ocultos, metadatos de macOS y miniaturas de Windows: se ignoran sin listarlos. */
export function isIgnored(p: string): boolean {
  const parts = normalizePath(p).split("/").filter(Boolean);
  if (parts.some((s) => s === "__MACOSX" || s.startsWith("."))) return true;
  const b = (parts[parts.length - 1] ?? "").toLowerCase();
  return b === "thumbs.db" || b === ".ds_store" || b === "desktop.ini";
}

/** Rutas con `..` o absolutas (protección en ZIP). */
export function hasUnsafePath(p: string): boolean {
  const n = p.replace(/\\/g, "/");
  return n.startsWith("/") || /^[a-zA-Z]:/.test(n) || n.split("/").some((s) => s === "..");
}

export function isAcceptedImage(p: string): boolean {
  return (ACCEPTED_EXTENSIONS as readonly string[]).includes(extensionOf(p));
}

let counter = 0;
const newId = () => `img-${Date.now().toString(36)}-${(counter++).toString(36)}`;

export interface CollectResult {
  accepted: InputFile[];
  rejected: Rejected[];
  /** Mensaje si la carga completa supera los límites (no se procesa nada). */
  limitError?: string;
}

/**
 * Filtra candidatos: ignora ocultos, rechaza extensiones no admitidas, vacíos y duplicados
 * (misma ruta relativa, sin distinguir mayúsculas, y mismo tamaño), y aplica los límites de la carga.
 * `existing` son las imágenes ya aceptadas en la misma carga (para detectar duplicados entre selecciones).
 */
export function collect(candidates: Candidate[], existing: InputFile[] = []): CollectResult {
  const accepted: InputFile[] = [];
  const rejected: Rejected[] = [];
  const seen = new Set(existing.map((f) => dupKey(f.relativePath, f.file.size)));
  for (const c of candidates) {
    const rel = normalizePath(c.relativePath || c.file.name);
    const name = baseName(rel);
    if (isIgnored(rel)) continue;
    const base = { name, relativePath: rel, origin: c.origin };
    if (hasUnsafePath(c.relativePath || "")) {
      rejected.push({ ...base, reason: "invalid-path" });
      continue;
    }
    if (extensionOf(rel) === ".zip") {
      rejected.push({ ...base, reason: "nested-zip" });
      continue;
    }
    if (!isAcceptedImage(rel)) {
      rejected.push({ ...base, reason: "extension" });
      continue;
    }
    if (c.file.size === 0) {
      rejected.push({ ...base, reason: "empty" });
      continue;
    }
    const key = dupKey(rel, c.file.size);
    if (seen.has(key)) {
      rejected.push({ ...base, reason: "duplicate" });
      continue;
    }
    seen.add(key);
    accepted.push({ id: newId(), name, relativePath: rel, origin: c.origin, file: c.file });
  }
  const total = existing.length + accepted.length;
  const bytes = [...existing, ...accepted].reduce((s, f) => s + f.file.size, 0);
  let limitError: string | undefined;
  if (total > MAX_IMAGES) limitError = `La carga tiene ${total} imágenes; el máximo es ${MAX_IMAGES}.`;
  else if (bytes > MAX_TOTAL_BYTES) limitError = `La carga ocupa ${(bytes / 1048576).toFixed(0)} MB; el máximo es 500 MB.`;
  return { accepted, rejected, ...(limitError ? { limitError } : {}) };
}

function dupKey(rel: string, size: number) {
  return `${normalizePath(rel).toLowerCase()}|${size}`;
}

/** Archivos de un <input type="file"> (con `webkitdirectory` traen `webkitRelativePath`). */
export function fromFileList(list: FileList | File[], origin: Origin): Candidate[] {
  return Array.from(list, (file) => ({
    file,
    relativePath: (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name,
    origin,
  }));
}

/** Recorre lo soltado en la zona de carga (carpetas con subcarpetas vía `webkitGetAsEntry`). */
export async function fromDataTransfer(dt: DataTransfer): Promise<{ candidates: Candidate[]; zips: File[] }> {
  const candidates: Candidate[] = [];
  const zips: File[] = [];
  const entries: FileSystemEntry[] = [];
  const looseFiles: File[] = [];
  for (const item of Array.from(dt.items)) {
    if (item.kind !== "file") continue;
    const entry = item.webkitGetAsEntry?.();
    if (entry) entries.push(entry);
    else {
      const f = item.getAsFile();
      if (f) looseFiles.push(f);
    }
  }
  const pushFile = (file: File, rel: string, inFolder: boolean) => {
    if (!inFolder && extensionOf(file.name) === ".zip") zips.push(file);
    else candidates.push({ file, relativePath: rel, origin: inFolder ? "carpeta" : "archivo" });
  };
  for (const f of looseFiles) pushFile(f, f.name, false);
  for (const entry of entries) await walkEntry(entry, "", false, pushFile);
  return { candidates, zips };
}

async function walkEntry(
  entry: FileSystemEntry,
  prefix: string,
  inFolder: boolean,
  push: (f: File, rel: string, inFolder: boolean) => void,
): Promise<void> {
  const rel = prefix ? `${prefix}/${entry.name}` : entry.name;
  if (entry.isFile) {
    const file = await new Promise<File>((res, rej) => (entry as FileSystemFileEntry).file(res, rej));
    push(file, rel, inFolder);
    return;
  }
  if (entry.isDirectory) {
    if (isIgnored(rel)) return;
    const reader = (entry as FileSystemDirectoryEntry).createReader();
    // readEntries devuelve los hijos por bloques: hay que llamarlo hasta que devuelva vacío.
    for (;;) {
      const batch = await new Promise<FileSystemEntry[]>((res, rej) => reader.readEntries(res, rej));
      if (!batch.length) break;
      for (const child of batch) await walkEntry(child, rel, true, push);
    }
  }
}
