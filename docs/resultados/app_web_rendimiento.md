# Rendimiento y memoria de la app web (Adenda v8.0 §5.3 y §6)

Generado: 2026-11-08T21:38:26.628Z · build de producción en `vite preview` con las cabeceras de §5.4 · imágenes crudas de HAM10000 de **train** (JPEG 600×450).

## Tiempo por imagen — chromium 158.0.8127.18

Equipo: 12th Gen Intel(R) Core(TM) i5-12400F (12 hilos lógicos), 16 GB de RAM; inferencia en CPU (WASM); Modelo listo (WASM, 4 hilos).

| Medida | Valor |
|---|---|
| Carga inicial (abrir la página hasta «Modelo listo») | 1.5 s |
| Por imagen en el worker: media | **59 ms** |
| Por imagen: mediana / p95 / máx. | 52 / 79 / 203 ms |
| 50 imágenes, tiempo de pared (incluye la interfaz) | 3.4 s (69 ms por imagen) |
| Objetivo ≤ 1.5 s por imagen | ✅ cumple |

## Tiempo por imagen — firefox 159.0

Equipo: 12th Gen Intel(R) Core(TM) i5-12400F (12 hilos lógicos), 16 GB de RAM; inferencia en CPU (WASM); Modelo listo (WASM, 4 hilos).

| Medida | Valor |
|---|---|
| Carga inicial (abrir la página hasta «Modelo listo») | 4.2 s |
| Por imagen en el worker: media | **63 ms** |
| Por imagen: mediana / p95 / máx. | 59 / 66 / 213 ms |
| 50 imágenes, tiempo de pared (incluye la interfaz) | 3.5 s (70 ms por imagen) |
| Objetivo ≤ 1.5 s por imagen | ✅ cumple |

## Memoria con 300 imágenes seguidas — Chromium

`performance.measureUserAgentSpecificMemory()` (página + worker + memoria WASM). 300 imágenes de train en una sola carga.

| Momento | Memoria |
|---|---|
| Inicio (modelo cargado, antes de cargar imágenes) | 96.4 MB |
| Tras las primeras ~10 imágenes | 97.4 MB |
| Al terminar las 300 | 99.3 MB |
| Tras «Nueva carga» | 98.0 MB |

Crecimiento inicio → final: **3.0 %** (criterio ≤ 25 %: ✅ cumple). Desde las primeras ~10 imágenes → final: 2.0 %.

Tiempo de pared de las 300 imágenes: 60.9 s, que incluye la medición intermedia de memoria (60.0 s; la API espera a una recolección de basura). Tiempo por imagen en el worker (primeras 50 filas de la tabla): media 52 ms, mediana 50 ms. La medición final tardó 60.0 s.

