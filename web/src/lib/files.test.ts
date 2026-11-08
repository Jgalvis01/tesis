import { describe, expect, it } from "vitest";
import { collect, extensionOf, fromFileList, hasUnsafePath, isIgnored, MAX_IMAGES, type Candidate } from "./files";

const mk = (path: string, size = 10, origin: Candidate["origin"] = "carpeta"): Candidate => ({
  file: new File([new Uint8Array(size)], path.split("/").pop()!),
  relativePath: path,
  origin,
});

describe("filtros", () => {
  it("extensiones sin distinguir mayúsculas", () => {
    expect(extensionOf("a/B.JPG")).toBe(".jpg");
    expect(extensionOf("x.WebP")).toBe(".webp");
    expect(extensionOf("sin_extension")).toBe("");
  });

  it("ignora ocultos, __MACOSX, Thumbs.db y .DS_Store", () => {
    expect(isIgnored("__MACOSX/a/._img.jpg")).toBe(true);
    expect(isIgnored("carpeta/.oculto.jpg")).toBe(true);
    expect(isIgnored(".git/x.png")).toBe(true);
    expect(isIgnored("a/Thumbs.db")).toBe(true);
    expect(isIgnored("a/.DS_Store")).toBe(true);
    expect(isIgnored("a/b/lesion.jpg")).toBe(false);
  });

  it("rutas inseguras", () => {
    expect(hasUnsafePath("../x.jpg")).toBe(true);
    expect(hasUnsafePath("a/../../x.jpg")).toBe(true);
    expect(hasUnsafePath("/abs/x.jpg")).toBe(true);
    expect(hasUnsafePath("C:\\x.jpg")).toBe(true);
    expect(hasUnsafePath("a/b..c/x.jpg")).toBe(false);
  });
});

describe("collect", () => {
  it("acepta imágenes válidas y lista rechazos con su motivo", () => {
    const r = collect([
      mk("lote/a.jpg"),
      mk("lote/sub/b.PNG"),
      mk("lote/c.bmp"),
      mk("lote/d.webp"),
      mk("lote/e.jpeg"),
      mk("lote/notas.txt"),
      mk("lote/vacia.jpg", 0),
      mk("lote/.oculta.jpg"),
      mk("lote/__MACOSX/x.jpg"),
      mk("lote/Thumbs.db"),
      mk("lote/interno.zip"),
    ]);
    expect(r.accepted.map((a) => a.relativePath)).toEqual(["lote/a.jpg", "lote/sub/b.PNG", "lote/c.bmp", "lote/d.webp", "lote/e.jpeg"]);
    expect(r.rejected.map((x) => [x.name, x.reason])).toEqual([
      ["notas.txt", "extension"],
      ["vacia.jpg", "empty"],
      ["interno.zip", "nested-zip"],
    ]);
    expect(r.limitError).toBeUndefined();
  });

  it("detecta duplicados (misma ruta sin distinguir mayúsculas y mismo tamaño), también entre selecciones", () => {
    const first = collect([mk("a/x.jpg", 5)]);
    const second = collect([mk("A/X.JPG", 5), mk("a/x.jpg", 6)], first.accepted);
    expect(second.rejected.map((x) => x.reason)).toEqual(["duplicate"]);
    expect(second.accepted).toHaveLength(1);
  });

  it("ids únicos y nombre base", () => {
    const r = collect([mk("a/x.jpg"), mk("b/x.jpg")]);
    expect(new Set(r.accepted.map((a) => a.id)).size).toBe(2);
    expect(r.accepted.every((a) => a.name === "x.jpg")).toBe(true);
  });

  it("límite de 500 imágenes por carga", () => {
    const many = Array.from({ length: MAX_IMAGES + 1 }, (_, i) => mk(`l/${i}.jpg`));
    expect(collect(many).limitError).toMatch(/501 imágenes/);
    expect(collect(many.slice(0, MAX_IMAGES)).limitError).toBeUndefined();
  });

  it("fromFileList usa webkitRelativePath si existe", () => {
    const f = new File([new Uint8Array(3)], "x.jpg");
    Object.defineProperty(f, "webkitRelativePath", { value: "carpeta/sub/x.jpg" });
    expect(fromFileList([f], "carpeta")[0].relativePath).toBe("carpeta/sub/x.jpg");
    expect(fromFileList([new File([new Uint8Array(3)], "y.jpg")], "archivo")[0].relativePath).toBe("y.jpg");
  });
});
