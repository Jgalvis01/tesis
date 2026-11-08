// Decodificación de imágenes en el navegador (worker o hilo principal).
// `imageOrientation: "from-image"` aplica la orientación EXIF, igual que `cv2.imread` (IMREAD_COLOR).
// `colorSpaceConversion: "none"` evita la gestión de color, que cv2 tampoco aplica.
// El alfa se descarta después (RGBA → RGB). Las imágenes con transparencia se componen sobre el lienzo
// premultiplicado, así que el RGB de los píxeles semitransparentes puede diferir del de cv2.imread
// (limitación documentada; las imágenes dermatoscópicas JPEG no tienen alfa).

import type { RgbaLike } from "./preprocess";

export class DecodeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "DecodeError";
  }
}

/** Dimensiones máximas aceptadas (lado), para no agotar la memoria con imágenes gigantes. */
export const MAX_SIDE = 12000;

export async function decodeToRgba(blob: Blob): Promise<RgbaLike> {
  let bmp: ImageBitmap;
  try {
    bmp = await createImageBitmap(blob, {
      imageOrientation: "from-image",
      premultiplyAlpha: "none",
      colorSpaceConversion: "none",
    });
  } catch {
    throw new DecodeError("No se pudo decodificar la imagen.");
  }
  try {
    const { width, height } = bmp;
    if (width < 1 || height < 1) throw new DecodeError("La imagen está vacía.");
    if (width > MAX_SIDE || height > MAX_SIDE) throw new DecodeError(`La imagen supera ${MAX_SIDE} px de lado.`);
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d", { willReadFrequently: true, colorSpace: "srgb", alpha: true });
    if (!ctx) throw new DecodeError("No hay contexto 2D disponible.");
    ctx.drawImage(bmp, 0, 0);
    const img = ctx.getImageData(0, 0, width, height, { colorSpace: "srgb" });
    return { width, height, data: img.data };
  } finally {
    bmp.close();
  }
}

/** RGB uint8 → PNG (para la vista de detalle de la imagen preprocesada). */
export async function rgbToPngBlob(img: { width: number; height: number; data: Uint8Array }): Promise<Blob> {
  const canvas = new OffscreenCanvas(img.width, img.height);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("No hay contexto 2D disponible.");
  const rgba = new Uint8ClampedArray(img.width * img.height * 4);
  for (let i = 0, j = 0; i < img.data.length; i += 3, j += 4) {
    rgba[j] = img.data[i];
    rgba[j + 1] = img.data[i + 1];
    rgba[j + 2] = img.data[i + 2];
    rgba[j + 3] = 255;
  }
  ctx.putImageData(new ImageData(rgba, img.width, img.height), 0, 0);
  return canvas.convertToBlob({ type: "image/png" });
}
