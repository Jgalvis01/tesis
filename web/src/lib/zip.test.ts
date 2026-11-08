import JSZip from "jszip";
import { describe, expect, it } from "vitest";
import { readZip, ZipError } from "./zip";

async function makeZip(files: Record<string, Uint8Array | string>, name = "lote.zip"): Promise<File> {
  const z = new JSZip();
  for (const [p, d] of Object.entries(files)) z.file(p, d);
  const buf = await z.generateAsync({ type: "uint8array", compression: "DEFLATE" });
  return new File([buf as BlobPart], name);
}

const img = (n = 64) => new Uint8Array(n).fill(7);

describe("readZip", () => {
  it("lee subcarpetas, ignora __MACOSX y ocultos, y rechaza lo no admitido", async () => {
    const zip = await makeZip({
      "a.jpg": img(),
      "sub/b.png": img(),
      "sub/deep/c.JPEG": img(),
      "__MACOSX/sub/._b.png": img(),
      "sub/.DS_Store": img(),
      "notas.txt": "hola",
      "anidado.zip": img(),
    });
    const r = await readZip(zip);
    expect(r.candidates.map((c) => c.relativePath).sort()).toEqual(["lote.zip/a.jpg", "lote.zip/sub/b.png", "lote.zip/sub/deep/c.JPEG"]);
    expect(r.candidates.every((c) => c.origin === "zip")).toBe(true);
    expect(r.candidates.find((c) => c.relativePath.endsWith("b.png"))!.file.type).toBe("image/png");
    expect(r.rejected.map((x) => [x.name, x.reason]).sort()).toEqual([
      ["anidado.zip", "nested-zip"],
      ["notas.txt", "extension"],
    ]);
  });

  it("conserva el contenido de cada imagen", async () => {
    const data = new Uint8Array([1, 2, 3, 4, 5]);
    const r = await readZip(await makeZip({ "x.jpg": data }));
    expect(new Uint8Array(await r.candidates[0].file.arrayBuffer())).toEqual(data);
  });

  it("rechaza entradas con rutas ..", async () => {
    // JSZip normaliza las rutas al crear, así que se escribe la entrada maliciosa a mano en el índice.
    const z = new JSZip();
    z.file("ok.jpg", img());
    z.file("XX/evil.jpg", img());
    let buf = await z.generateAsync({ type: "uint8array" });
    const enc = new TextEncoder();
    const from = enc.encode("XX/evil.jpg");
    const to = enc.encode("../evil.jpg");
    buf = replaceAll(buf, from, to);
    const r = await readZip(new File([buf as BlobPart], "malo.zip"));
    expect(r.candidates.map((c) => c.relativePath)).toEqual(["malo.zip/ok.jpg"]);
    expect(r.rejected.map((x) => x.reason)).toEqual(["invalid-path"]);
  });

  it("rechaza si hay más imágenes que el límite", async () => {
    const files = Object.fromEntries(Array.from({ length: 6 }, (_, i) => [`${i}.jpg`, img()]));
    await expect(readZip(await makeZip(files), { maxImages: 5, maxTotalBytes: 1e9 })).rejects.toThrow(/6 imágenes/);
  });

  it("rechaza por tamaño descomprimido declarado antes de extraer (bomba ZIP)", async () => {
    // 2 MB de ceros comprimen a unos pocos KB.
    const zip = await makeZip({ "bomba.jpg": new Uint8Array(2 * 1024 * 1024) });
    expect(zip.size).toBeLessThan(64 * 1024);
    await expect(readZip(zip, { maxImages: 500, maxTotalBytes: 1024 * 1024 })).rejects.toThrow(ZipError);
  });

  it("rechaza archivos que no son ZIP", async () => {
    await expect(readZip(new File([new Uint8Array([1, 2, 3])], "falso.zip"))).rejects.toThrow(/no es un ZIP válido/);
  });

  it("rechaza ZIP cifrados con un mensaje claro", async () => {
    const z = await makeZip({ "x.jpg": img() });
    const buf = new Uint8Array(await z.arrayBuffer());
    // Activa el bit 0 (cifrado) de las banderas en la cabecera local y en el directorio central.
    setEncryptedFlag(buf);
    await expect(readZip(new File([buf as BlobPart], "secreto.zip"))).rejects.toThrow(/contraseña/);
  });
});

function replaceAll(buf: Uint8Array, from: Uint8Array, to: Uint8Array): Uint8Array {
  const out = buf.slice();
  for (let i = 0; i <= out.length - from.length; i++) {
    if (from.every((b, k) => out[i + k] === b)) out.set(to, i);
  }
  return out;
}

function setEncryptedFlag(buf: Uint8Array) {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  for (let i = 0; i < buf.length - 4; i++) {
    const sig = dv.getUint32(i, true);
    if (sig === 0x04034b50) dv.setUint16(i + 6, dv.getUint16(i + 6, true) | 1, true); // cabecera local
    if (sig === 0x02014b50) dv.setUint16(i + 8, dv.getUint16(i + 8, true) | 1, true); // directorio central
  }
}
