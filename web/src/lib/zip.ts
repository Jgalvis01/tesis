// Lectura de ZIP en el navegador con JSZip, con subcarpetas y protección contra bombas ZIP:
// antes de extraer se suman los tamaños descomprimidos que declara el índice y se rechaza el archivo si
// pasa de 500 MB o si hay más de 500 imágenes. Durante la extracción se vuelve a contar lo realmente
// descomprimido, por si el índice miente. Se ignoran los ZIP anidados y las entradas con rutas `..`.
// Los ZIP cifrados se rechazan con un mensaje claro.

import JSZip from "jszip";
import {
  baseName,
  extensionOf,
  hasUnsafePath,
  isAcceptedImage,
  isIgnored,
  MAX_IMAGES,
  MAX_TOTAL_BYTES,
  normalizePath,
  type Candidate,
  type Rejected,
} from "./files";

export class ZipError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ZipError";
  }
}

export interface ZipLimits {
  maxImages: number;
  maxTotalBytes: number;
}

export const DEFAULT_ZIP_LIMITS: ZipLimits = { maxImages: MAX_IMAGES, maxTotalBytes: MAX_TOTAL_BYTES };

const MIME: Record<string, string> = {
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".png": "image/png",
  ".bmp": "image/bmp",
  ".webp": "image/webp",
};

/** Tamaño descomprimido declarado en el directorio central (campo interno de JSZip). */
function declaredSize(entry: JSZip.JSZipObject): number | undefined {
  const d = (entry as unknown as { _data?: { uncompressedSize?: number } })._data;
  return typeof d?.uncompressedSize === "number" ? d.uncompressedSize : undefined;
}

function isEncrypted(entry: JSZip.JSZipObject): boolean {
  // Bit 0 de las banderas de propósito general = cifrado.
  const flags = (entry as unknown as { _data?: unknown; options?: unknown; bitFlag?: number }).bitFlag;
  return typeof flags === "number" && (flags & 1) === 1;
}

export interface ZipReadResult {
  candidates: Candidate[];
  rejected: Rejected[];
}

export async function readZip(zipFile: Blob & { name?: string }, limits: ZipLimits = DEFAULT_ZIP_LIMITS): Promise<ZipReadResult> {
  const zipName = zipFile.name ?? "archivo.zip";
  let zip: JSZip;
  try {
    zip = await JSZip.loadAsync(await zipFile.arrayBuffer(), { checkCRC32: true });
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    if (/encrypt/i.test(msg)) throw new ZipError(`«${zipName}» está protegido con contraseña; no se admiten ZIP cifrados.`);
    throw new ZipError(`«${zipName}» no es un ZIP válido o está dañado.`);
  }

  const entries = Object.values(zip.files).filter((e) => !e.dir);
  if (entries.some(isEncrypted)) throw new ZipError(`«${zipName}» está protegido con contraseña; no se admiten ZIP cifrados.`);

  const rejected: Rejected[] = [];
  const images: JSZip.JSZipObject[] = [];
  for (const e of entries) {
    const rel = normalizePath(e.name);
    // JSZip >= 3.8 sanea `name` (quita `../`) y conserva el original en `unsafeOriginalName`.
    const original = (e as JSZip.JSZipObject & { unsafeOriginalName?: string }).unsafeOriginalName ?? e.name;
    if (hasUnsafePath(original)) {
      rejected.push({ name: baseName(rel), relativePath: rel, origin: "zip", reason: "invalid-path" });
      continue;
    }
    if (isIgnored(rel)) continue;
    if (extensionOf(rel) === ".zip") {
      rejected.push({ name: baseName(rel), relativePath: rel, origin: "zip", reason: "nested-zip" });
      continue;
    }
    if (!isAcceptedImage(rel)) {
      rejected.push({ name: baseName(rel), relativePath: rel, origin: "zip", reason: "extension" });
      continue;
    }
    images.push(e);
  }

  if (images.length > limits.maxImages) {
    throw new ZipError(`«${zipName}» contiene ${images.length} imágenes; el máximo por carga es ${limits.maxImages}.`);
  }
  const declared = entries.reduce((s, e) => s + (declaredSize(e) ?? 0), 0);
  if (declared > limits.maxTotalBytes) {
    throw new ZipError(
      `«${zipName}» ocuparía ${(declared / 1048576).toFixed(0)} MB descomprimido; el máximo es ${(limits.maxTotalBytes / 1048576).toFixed(0)} MB.`,
    );
  }

  const candidates: Candidate[] = [];
  let extracted = 0;
  for (const e of images) {
    const rel = normalizePath(e.name);
    let data: Uint8Array;
    try {
      data = await e.async("uint8array");
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (/encrypt/i.test(msg)) throw new ZipError(`«${zipName}» está protegido con contraseña; no se admiten ZIP cifrados.`);
      rejected.push({ name: baseName(rel), relativePath: rel, origin: "zip", reason: "zip", detail: "Entrada dañada" });
      continue;
    }
    extracted += data.byteLength;
    if (extracted > limits.maxTotalBytes) {
      throw new ZipError(`«${zipName}» supera ${(limits.maxTotalBytes / 1048576).toFixed(0)} MB al descomprimirse.`);
    }
    const file = new File([data as BlobPart], baseName(rel), {
      type: MIME[extensionOf(rel)] ?? "application/octet-stream",
      lastModified: e.date?.getTime?.() ?? 0,
    });
    candidates.push({ file, relativePath: `${zipName}/${rel}`, origin: "zip" });
  }
  return { candidates, rejected };
}
