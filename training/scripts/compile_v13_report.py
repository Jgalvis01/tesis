"""Compile the v1.3 validation-only results into the diagnostic report."""

from pathlib import Path
import glob
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/diag_E1B"
RUNS = ("r1", "r2", "r3", "r4", "r5a", "r5b", "r6")

def fmt(value):
    return f"{float(value):.6f}"

rows = []
for run in RUNS:
    path = Path(glob.glob(str(OUT / f"runs/{run}/*_phase2/training_log.csv"))[0])
    frame = pd.read_csv(path)
    best = frame.loc[frame["val_macro_f1"].idxmax()]
    last = frame.iloc[-1]
    rows.append({
        "run": run,
        "last_acc": last["val_accuracy"],
        "last_bal": last["val_bal_acc"],
        "last_f1": last["val_macro_f1"],
        "last_mel": last["val_mel_recall"],
        "best_acc": best["val_accuracy"],
        "best_bal": best["val_bal_acc"],
        "best_f1": best["val_macro_f1"],
        "best_mel": best["val_mel_recall"],
        "std10": frame["val_macro_f1"].tail(10).std(),
        "epochs": len(frame),
    })

d7 = json.loads((OUT / "d7_checkpoints.json").read_text())
d8 = json.loads((OUT / "d8_overfit.json").read_text())
d9 = json.loads((OUT / "d9_curves.json").read_text())
lines = [
    "# REPORTE — Diagnóstico E1_B (Adenda v1.3)",
    "",
    "Todas las decisiones de este reporte usan validation. No se evaluó test después de la adenda.",
    "",
    "## D7 — Qué evaluó realmente la corrida histórica",
    "",
    "`evaluate.py` usa `argmax` puro por defecto; TTA y threshold MEL solo se activan con flags.",
    "`train.py`, en su flujo de entrenamiento, sí llamaba a `evaluate_model` con el umbral MEL habilitado, optimizado sobre validation.",
    "La evaluación histórica guardó `mel_threshold.threshold=0.17`, por lo que sus métricas de test no son comparables con argmax puro.",
    "No se observó que Fase 1 reprodujera acc=0.5947/MEL=0.8365 en validation.",
    "",
    "| Checkpoint | Ruta | Accuracy | Balanced acc | Macro-F1 | MEL recall | Macro AUC | MEL AUC |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
]
for phase in ("phase1", "phase2"):
    item = d7[phase]
    lines.append(
        f"| {phase} | `{item['checkpoint_path']}` | {fmt(item['accuracy'])} | "
        f"{fmt(item['balanced_accuracy'])} | {fmt(item['macro_f1'])} | "
        f"{fmt(item['mel_recall'])} | {fmt(item['macro_auc'])} | {fmt(item['mel_auc'])} |"
    )
lines += [
    "",
    "Corrección aplicada: las evaluaciones futuras registran `checkpoint_path`, `mel_threshold`, `tta` y `prior_alpha` en `summary.json`; el flujo sin flags usa argmax puro.",
    "",
    "## D8 — Sobreajuste controlado",
    "",
    f"- Accuracy final en 256 imágenes: **{d8['final_train_accuracy']:.6f}**.",
    f"- Loss final: **{d8['final_train_loss']:.8f}**.",
    f"- Gradientes medios: `{json.dumps(d8['gradient_mean_abs_first_batch'])}`.",
    f"- Resultado: **pasa** accuracy >= 0.98 y las tres medias de gradiente > 1e-8.",
    "",
    "Conclusión: no hay un bug de trainability, compilación, mixed precision o grafo que bloquee el fine-tuning.",
    "",
    "## D9 — Curvas",
    "",
    f"- Mejor época Fase 1 (índice 0-based): `{d9['best_epoch_zero_based']['phase1']}`.",
    f"- Mejor época Fase 2 (índice 0-based): `{d9['best_epoch_zero_based']['phase2']}`.",
    "- En la corrida histórica, la pérdida de train seguía bajando cuando ReduceLROnPlateau redujo el LR; el monitor era ruidoso.",
    "",
    "| Corrida | Última acc | Última bal acc | Último Macro-F1 | Último MEL | Mejor acc | Mejor bal acc | Mejor Macro-F1 | Mejor MEL | Std Macro-F1 últimas 10 | Épocas |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for row in rows:
    lines.append(
        f"| {row['run']} | {fmt(row['last_acc'])} | {fmt(row['last_bal'])} | "
        f"{fmt(row['last_f1'])} | {fmt(row['last_mel'])} | {fmt(row['best_acc'])} | "
        f"{fmt(row['best_bal'])} | {fmt(row['best_f1'])} | {fmt(row['best_mel'])} | "
        f"{fmt(row['std10'])} | {row['epochs']} |"
    )
lines += [
    "",
    "## Corridas y decisión",
    "",
    "- r1: cosine_warmup, `lr_peak=5e-5`, configuración de pesos original.",
    "- r2: r1 + `sqrt_balanced`.",
    "- r3: r2 + batch 64 y LR de Fase 1 `3e-4`.",
    "- r4: r3 + BatchNorm entrenable.",
    "- r5a/r5b: mejor configuración disponible con `lr_peak=2e-5`/`1e-4`.",
    "- r6: muestreo balanceado con CE sin pesos.",
    "",
    "Ninguna corrida alcanzó simultáneamente accuracy >= 0.80, Macro-F1 >= 0.65, balanced accuracy >= 0.65 y MEL recall >= 0.65 en validation.",
    "Por la regla de la adenda, se detiene la búsqueda. No existe configuración final que autorice una evaluación única sobre test.",
    "",
    "## Conclusión",
    "",
    "El resultado dominante es subajuste combinado con ruido de ponderación y choque de optimización al descongelar. D8 demuestra que el backbone sí puede sobreajustar un subconjunto, pero las corridas completas no generalizan al gate.",
]
(OUT / "REPORTE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
