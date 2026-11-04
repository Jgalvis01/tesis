"""
Informe de la Fase E2 (Adenda v7.0 §4): `docs/resultados/fase_e2_test.md` y `docs/resultados/fase_e2/roc_mel.png`.

Solo lee: `experiments/suite_main_v2/phase_e2/*` (preregistro y resultados de test), los `DONE.json` /
`val_summary_last.json` del cribado y, para la comparación a 224 px, los artefactos de `suite_main_v1`
(`phase_e/val_repredicted/*.npy`, `<arch>/seed<N>/test_probs.npy`, `test_labels.npy`). No escribe en
ninguna carpeta de `experiments/`.
"""

from __future__ import annotations

import sys
import json
from pathlib import Path

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import numpy as np

from scripts.phase_e2 import (
    ARCHS, CLASS_ORDER, GATE, MODES, PHASE_DIR, DOCS_PHASE_DIR, REPO_ROOT, SCREEN_DIR, MEL_IDX,
    apply_temperature, decision_metrics, mel_auc, macro_auc_ovr, mean_std,
)

V1_DIR = TRAINING_DIR / "experiments" / "suite_main_v1"
V1_ARCHS = ("densenet121", "resnet50", "mobilenetv3", "densenet121_bilstm", "cnn_bilstm")
V1_LABEL = {
    "densenet121": "DenseNet121", "resnet50": "ResNet50", "mobilenetv3": "MobileNetV3",
    "densenet121_bilstm": "DenseNet121-BiLSTM", "cnn_bilstm": "CNN-BiLSTM",
}
V2_LABEL = {"mobilenetv3": "MobileNetV3", "efficientnetv2s": "EfficientNetV2-S", "densenet121": "DenseNet121",
            "convnext_tiny": "ConvNeXt-Tiny"}
MODE_LABEL = {
    "argmax": "`argmax`", "equilibrado": "Equilibrado", "alta_sensibilidad": "Alta sensibilidad", "youden": "Youden",
}
METRIC_LABEL = {
    "accuracy": "Accuracy", "balanced_accuracy": "Balanced acc", "macro_f1": "Macro-F1",
    "weighted_f1": "Weighted-F1", "mel_sensitivity": "Sensibilidad MEL", "mel_specificity": "Especificidad MEL",
    "mel_precision": "Precisión MEL", "mel_auc": "AUC MEL", "macro_auc_ovr": "AUC macro (OvR)",
    "mel_auc_raw": "AUC MEL sin calibrar (sin IC)",
}
REPORT_MD = REPO_ROOT / "docs" / "resultados" / "fase_e2_test.md"
ROC_PNG = DOCS_PHASE_DIR / "roc_mel.png"


def _load(name: str):
    return json.loads((PHASE_DIR / name).read_text(encoding="utf-8"))


def f4(x) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"


def ms(d: dict) -> str:
    return f"{d['mean']:.4f} ± {d['std']:.4f}"


def sd(x) -> str:
    return "—" if x is None else f"{x:+.4f}"


def tstr(t) -> str:
    if t is None:
        return "—"
    return f"{t:.3f}" if abs(round(t, 2) - t) > 1e-9 else f"{t:.2f}"


# ---------------------------------------------------------------------------------------------
# Datos auxiliares
# ---------------------------------------------------------------------------------------------
def screen_rows() -> list[dict]:
    rows = []
    for arch in ("densenet121", "mobilenetv3", "efficientnetv2s", "convnext_tiny"):
        rd = SCREEN_DIR / arch / "seed42"
        done = json.loads((rd / "DONE.json").read_text(encoding="utf-8"))
        y = np.load(rd / "val_labels.npy")
        p = np.load(rd / "val_last_probs.npy")
        m = decision_metrics(y, np.argmax(p, 1))
        m["mel_auc"] = mel_auc(y, p)
        rows.append({"arch": arch, "params": done["total_params"], "sec_per_epoch": done["sec_per_epoch"], **m})
    return rows


def v1_individuals() -> dict:
    """224 px (main_v1, last_model.keras, sin TTA, argmax): val re-predicho y test, por arquitectura."""
    y_val = np.load(V1_DIR / "phase_e" / "val_repredicted" / "val_labels.npy")
    out = {}
    for arch in V1_ARCHS:
        val_runs, test_runs = [], []
        for seed in (42, 43, 44):
            pv = np.load(V1_DIR / "phase_e" / "val_repredicted" / f"{arch}_seed{seed}_val_probs.npy")
            mv = decision_metrics(y_val, np.argmax(pv, 1))
            mv["mel_auc"] = mel_auc(y_val, pv)
            mv["macro_auc_ovr"] = macro_auc_ovr(y_val, pv)
            val_runs.append(mv)
            rd = V1_DIR / arch / f"seed{seed}"
            yt = np.load(rd / "test_labels.npy")
            pt = np.load(rd / "test_probs.npy")
            mt = decision_metrics(yt, np.argmax(pt, 1))
            mt["mel_auc"] = mel_auc(yt, pt)
            mt["macro_auc_ovr"] = macro_auc_ovr(yt, pt)
            test_runs.append(mt)
        keys = list(val_runs[0])
        out[arch] = {
            "val": {k: mean_std([r[k] for r in val_runs]) for k in keys},
            "test": {k: mean_std([r[k] for r in test_runs]) for k in keys},
        }
    return out


def v2_individuals(prereg: dict, per_run: dict) -> dict:
    out = {}
    for arch in ARCHS:
        keys = [f"{arch}/seed{s}" for s in (42, 43, 44)]
        val = {k: mean_std([prereg["val_metrics_repredicted"][kk][k] for kk in keys])
               for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "mel_sensitivity",
                         "mel_specificity", "mel_auc", "macro_auc_ovr")}
        test = {k: mean_std([per_run[kk]["argmax"][k] for kk in keys])
                for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "mel_sensitivity",
                          "mel_specificity", "macro_auc_ovr")}
        # AUC MEL sin calibrar en test, para comparar con val y con 224 px (también sin calibrar)
        test["mel_auc"] = mean_std([per_run[kk]["argmax"]["mel_auc_raw"] for kk in keys])
        out[arch] = {"val": val, "test": test}
    return out


# ---------------------------------------------------------------------------------------------
# Figura
# ---------------------------------------------------------------------------------------------
def roc_figure(prereg: dict, dep: dict, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    dk = dep["key"]
    arch, seed = dk.split("/seed")
    d = PHASE_DIR / "test" / f"{arch}_seed{seed}"
    y = np.load(d / "test_labels.npy")
    pc = apply_temperature(np.load(d / "test_probs.npy"), float(dep["T"]))
    fpr, tpr, _ = roc_curve((y == MEL_IDX).astype(int), pc[:, MEL_IDX])
    auc = dep["metrics"]["argmax"]["mel_auc"]

    ink, ink2, grid = "#0b0b0b", "#52514e", "#e4e3df"
    colors = {"equilibrado": "#2a78d6", "alta_sensibilidad": "#eb6834", "youden": "#1baf7a"}
    markers = {"equilibrado": "o", "alta_sensibilidad": "s", "youden": "D"}
    sizes = {"equilibrado": 70, "alta_sensibilidad": 190, "youden": 55}
    # Etiquetas en la zona vacía bajo la curva, con líneas guía (alta sensibilidad y Youden pueden coincidir)
    label_pos = {"alta_sensibilidad": (0.30, 0.70), "youden": (0.30, 0.58), "equilibrado": (0.30, 0.46)}

    fig, ax = plt.subplots(figsize=(6.4, 6.0), dpi=200)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.plot([0, 1], [0, 1], color=grid, lw=1.2, ls="--", zorder=1)
    ax.plot(fpr, tpr, color=ink2, lw=2, zorder=2)
    for mode in ("equilibrado", "alta_sensibilidad", "youden"):
        m = dep["metrics"][mode]
        if not m.get("applies") or m.get("threshold") is None:
            continue
        x, yv = 1 - m["mel_specificity"], m["mel_sensitivity"]
        if mode == "alta_sensibilidad":
            ax.scatter([x], [yv], s=sizes[mode], marker=markers[mode], facecolor="none",
                       edgecolor=colors[mode], linewidth=2, zorder=3)
        else:
            ax.scatter([x], [yv], s=sizes[mode], marker=markers[mode], color=colors[mode],
                       edgecolor="#fcfcfb", linewidth=1.5, zorder=4)
        label = f"{MODE_LABEL[mode]} (t = {tstr(m['threshold'])})\nsens {yv:.3f} · esp {1 - x:.3f}"
        ax.annotate(label, (x, yv), xytext=label_pos[mode], textcoords="data", fontsize=8,
                    color=ink, va="center",
                    arrowprops=dict(arrowstyle="-", color=colors[mode], lw=1.0, shrinkB=6))
    ax.set_xlim(-0.01, 1.0)
    ax.set_ylim(0.0, 1.01)
    ax.set_xlabel("1 − especificidad MEL (tasa de falsos positivos)", color=ink2, fontsize=9)
    ax.set_ylabel("Sensibilidad MEL", color=ink2, fontsize=9)
    ax.set_title(f"ROC de melanoma en test — {V2_LABEL.get(arch, arch)} semilla {seed} "
                 f"(T = {dep['T']:.3f})\nAUC MEL = {auc:.4f}; umbrales fijados en val",
                 fontsize=9.5, color=ink, loc="left")
    ax.grid(color=grid, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(grid)
    ax.tick_params(colors=ink2, labelsize=8)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------------------------
def generate_report() -> str:
    prereg = _load("preregistro.json")
    per_run = _load("test_summary_runs.json")
    by_arch = _load("test_summary_archs.json")
    dep = _load("deployable_test_summary.json")
    done = _load("TEST_DONE.json")
    loader_check = _load("test_loader_check.json")
    sel = prereg["selection"]
    dk = dep["key"]
    dop = prereg["operating_points"][dk]
    L = []
    w = L.append

    # 1. Encabezado
    w("# Fase E2 — Selección del mejor modelo individual y evaluación final en test (`main_v2`, 384 px)")
    w("")
    w(f"- **Commit evaluado:** `{done['commit'][:7]}` · **Tag:** `{done['tag']}` (`{done['tag_commit'][:7]}`)")
    w(f"- **Fecha de la evaluación en test:** {done['completed_at'][:10]} · **Preregistro:** "
      f"{prereg['generated_at'][:10]} (`docs/resultados/fase_e2/preregistro.json`)")
    w(f"- **Split:** protocolo B, `ham10000_grouped_seed42.csv` (SHA-256 `{prereg['split']['sha256_16']}…`), "
      f"test `N = {done['n_test']:,}`; el loader de 384 px construye {loader_check['n_loader']:,} rutas, "
      f"el mismo conjunto de imágenes que el CSV" + (" y en el mismo orden." if loader_check['same_order_as_csv']
                                                     else " (en el orden del loader, que difiere del orden de filas del CSV)."))
    w("- **Modelos:** receta `pretrained_v2`, 384×384, `last_model.keras`, sin TTA. Sin ensembles ni promedio de semillas.")
    w(f"- **Repetición forzada:** {'sí — ' + str(done['retest_reason']) if done['force_retest'] else 'no'}.")
    w("")
    w("> **Segundo y último uso del test B.** El primero fue la Fase E de `main_v1` (27-oct-2026, tag "
      "`suite-main-v1-frozen`). Motivo: los modelos individuales a 224 px dieron 0.62–0.65 de Macro-F1 en "
      "test, y el cribado a 384 px mostró una mejora clara en val. Toda la selección (arquitectura, semilla, "
      "temperatura y umbrales) se fijó solo en val y quedó congelada en el tag antes de abrir test. "
      "**El resultado de test no cambia la selección.**")
    w("")

    # Resumen
    v2s = v2_individuals(prereg, per_run)
    dm = dep["metrics"]
    dci = dep["bootstrap"]["ci95"]
    w("## Resumen")
    w("")
    w(f"- **Arquitectura seleccionada (val):** {V2_LABEL[sel['winner']]}; δ = {sel['delta']:.4f}; empatada con "
      f"{', '.join(V2_LABEL[a] for a in sel['tied'] if a != sel['winner'])} y elegida por AUC MEL. "
      f"Con Macro-F1 puro habría ganado {V2_LABEL[sel['sensitivity']['macro_f1_puro']['winner']]}.")
    w(f"- **Modelo desplegable:** `{dk}` (semilla mediana), T = {dep['T']:.4f}.")
    w(f"- **Test, `argmax`:** Macro-F1 {dm['argmax']['macro_f1']:.4f} [{dci['argmax']['macro_f1'][0]:.4f}, "
      f"{dci['argmax']['macro_f1'][1]:.4f}], balanced acc {dm['argmax']['balanced_accuracy']:.4f}, accuracy "
      f"{dm['argmax']['accuracy']:.4f}, AUC MEL {dm['argmax']['mel_auc']:.4f}, sensibilidad MEL "
      f"{dm['argmax']['mel_sensitivity']:.4f}.")
    if dm["equilibrado"].get("applies"):
        w(f"- **Test, punto equilibrado (t = {tstr(dm['equilibrado']['threshold'])}):** sensibilidad MEL "
          f"{dm['equilibrado']['mel_sensitivity']:.4f}, especificidad {dm['equilibrado']['mel_specificity']:.4f}, "
          f"accuracy {dm['equilibrado']['accuracy']:.4f}, Macro-F1 {dm['equilibrado']['macro_f1']:.4f}.")
    n_gate = {m: sum(dm[m][c] >= v for c, v in GATE.items()) for m in MODES if dm[m].get("applies")}
    w("- **Gate en test (4 criterios):** " + "; ".join(f"{MODE_LABEL[m]} {n}/4" for m, n in n_gate.items())
      + ". No se alcanza en ningún punto: balanced accuracy y Macro-F1 quedan por debajo de 0.65.")
    v1s = v1_individuals()
    f224 = [v1s[a]["test"]["macro_f1"]["mean"] for a in V1_ARCHS]
    drops = [v2s[a]["val"]["macro_f1"]["mean"] - v2s[a]["test"]["macro_f1"]["mean"] for a in ARCHS]
    w(f"- **Frente a 224 px (individuales, test, `argmax`):** Macro-F1 medio de {V2_LABEL[sel['winner']]} a 384 px "
      f"{v2s[sel['winner']]['test']['macro_f1']['mean']:.4f}, frente a {min(f224):.4f}–{max(f224):.4f} de las "
      f"5 arquitecturas a 224 px. La caída val→test de Macro-F1 a 384 px es de {min(drops):.2f}–{max(drops):.2f}.")
    w("")

    # 2. Criterio
    w("## 1. Criterio de selección")
    w("")
    w("| Métrica | Papel | Motivo |")
    w("|---|---|---|")
    w("| **Macro-F1** | Principal | Pesa igual las 7 clases, así que las minoritarias cuentan lo mismo que `nv`. |")
    w("| **AUC MEL** | Desempate clínico | Mide la separación del melanoma sin depender del umbral. |")
    w("| Balanced accuracy | Referencia | Métrica oficial del ISIC 2018 Task 3 (Codella et al., 2019). |")
    w("| Accuracy y Weighted-F1 | Referencia | Las domina `nv` (67% del dataset). |")
    w("")
    w(f"Regla (§2.2 de la adenda): (a) media y desviación (ddof=1) de Macro-F1 entre las 3 semillas; "
      f"(b) margen de empate **δ = √(media de las varianzas entre semillas)**; (c) filtro 1: se descarta la "
      f"arquitectura con brecha media accuracy − Macro-F1 > {sel['gap_max']}; (d) filtro 2: empatan con la mejor "
      f"las no descartadas a ≤ δ; (e) desempate por mayor AUC MEL medio y, si la diferencia entre las dos "
      f"primeras es < {sel['auc_tie']}, por menos parámetros. Modelo desplegable: la semilla con el Macro-F1 "
      f"**mediano** de la ganadora.")
    w("")

    # 3. Cribado
    w("## 2. Cribado (val, semilla 42, 384 px, `val_last_probs.npy`, `argmax`)")
    w("")
    w("| Modelo | Parámetros | s/época | Accuracy | Balanced acc | Macro-F1 | Weighted-F1 | Sens. MEL | AUC MEL | Estado |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    rows = screen_rows()
    worst = min(rows, key=lambda r: r["macro_f1"])["arch"]
    for r in sorted(rows, key=lambda r: -r["macro_f1"]):
        st = "descartado" if r["arch"] == worst else "pasa a semillas 43/44"
        w(f"| {V2_LABEL[r['arch']]} | {r['params']:,} | {r['sec_per_epoch']:.1f} | {f4(r['accuracy'])} | "
          f"{f4(r['balanced_accuracy'])} | **{f4(r['macro_f1'])}** | {f4(r['weighted_f1'])} | "
          f"{f4(r['mel_sensitivity'])} | {f4(r['mel_auc'])} | {st} |")
    w("")
    w(f"ConvNeXt-Tiny quedó último en Macro-F1 de última época, con la mayor cantidad de parámetros "
      f"(28.0 M) y el mayor tiempo por época, por lo que no se entrenó con las semillas 43 y 44. "
      f"Solo aparece en esta tabla.")
    w("")

    # 4. Selección
    w("## 3. Selección de arquitectura (val re-predicho, 3 semillas, `argmax`)")
    w("")
    ver = prereg["val_verification"]
    min_agree = min(v["argmax_agree"] for v in ver.values())
    max_df1 = max(abs(v["delta_macro_f1"]) for v in ver.values())
    max_dp = max(v["max_abs_prob_delta"] for v in ver.values())
    w(f"Verificación de val (§2.1): las 9 corridas se re-predijeron con `predict_last_model_on_split` (la misma "
      f"función usada en test). `argmax` coincidente con `val_last_probs.npy` ≥ {min_agree:,} / 1,431 en todas "
      f"(umbral 1,428), etiquetas en el mismo orden; |ΔMacro-F1| máx. = {max_df1:.4f}, Δmax de probabilidad = "
      f"{max_dp:.2e} (informativos).")
    w("")
    w("| Arquitectura | Macro-F1 | Balanced acc | Accuracy | Weighted-F1 | AUC MEL | Brecha acc − Macro-F1 | Parámetros | s/época | Resultado |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    pa = sel["per_arch"]
    for arch in sorted(ARCHS, key=lambda a: -pa[a]["macro_f1"]["mean"]):
        r = pa[arch]
        if arch == sel["winner"]:
            res = "**ganadora**"
        elif arch in sel["discarded_by_gap"]:
            res = "descartada (brecha)"
        elif arch in sel["tied"]:
            res = "empatada"
        else:
            res = "fuera del margen"
        w(f"| {V2_LABEL[arch]} | **{ms(r['macro_f1'])}** | {ms(r['balanced_accuracy'])} | {ms(r['accuracy'])} | "
          f"{ms(r['weighted_f1'])} | {ms(r['mel_auc'])} | {r['gap_acc_minus_macro_f1']:.4f} | "
          f"{r['total_params']:,} | {r['sec_per_epoch']['mean']:.1f} | {res} |")
    w("")
    tb = sel["tiebreak"]
    w(f"- **δ = {sel['delta']:.4f}**. Mejor media: {V2_LABEL[sel['best_mean_macro_f1_arch']]}. "
      f"Descartadas por brecha: {', '.join(sel['discarded_by_gap']) or 'ninguna'}.")
    w(f"- **Empatadas (≤ δ):** {', '.join(V2_LABEL[a] for a in sel['tied'])}.")
    if tb:
        w(f"- **Desempate:** diferencia de AUC MEL entre las dos primeras = {tb['auc_mel_diff_top2']:.4f} "
          f"({'< 0.005 → menos parámetros' if sel['reason'] == 'empate_auc_mel_menos_parametros' else '≥ 0.005 → mayor AUC MEL'}).")
    w(f"- **Ganadora:** **{V2_LABEL[sel['winner']]}** (`{sel['reason']}`).")
    w("- El s/época de las semillas 43/44 varía mucho entre corridas de la misma arquitectura (carga de la "
      "máquina), así que es solo indicativo.")
    w("")
    w("### 3.1 Modelo desplegable")
    w("")
    f1s = prereg["deployable"]["macro_f1_by_seed"]
    w(f"Macro-F1 en val de {V2_LABEL[sel['winner']]} por semilla: "
      + ", ".join(f"{s}: {float(v):.4f}" for s, v in sorted(f1s.items())) +
      f". Semilla mediana → **{dk}**, temperatura **T = {prereg['deployable']['T']:.4f}**.")
    w("")

    # 5. Sensibilidad
    w("## 4. Análisis de sensibilidad de la regla (informativo, no cambia la selección)")
    w("")
    w("| Regla | Filtro de brecha | Margen | Empatadas | Ganadora |")
    w("|---|:---:|---:|---|---|")
    names = {"macro_f1_puro": "Macro-F1 puro (sin margen)", "margen_delta": "Margen δ (regla preregistrada)"}
    for k, v in sel["sensitivity"].items():
        nm = names.get(k, f"Margen fijo {v['margin']:.2f}")
        w(f"| {nm} | {'sí' if v['gap_filter_applied'] else 'no'} | {v['margin']:.4f} | "
          f"{', '.join(V2_LABEL[a] for a in v['tied'])} | **{V2_LABEL[v['winner']]}** |")
    w("")

    # 6. Comparación
    v2 = v2_individuals(prereg, per_run)
    v1 = v1_individuals()
    w("## 5. Comparación en test: individuales a 384 px frente a 224 px (`argmax`, media ± desviación ddof=1, 3 semillas)")
    w("")
    w("Las filas de 224 px son las corridas individuales de la Fase E de `main_v1` (`last_model.keras`, sin TTA), "
      "recalculadas leyendo sus probabilidades guardadas. Las medias de test coinciden con `fase_e_test.md` §3.2; "
      "allí la desviación es poblacional (ddof=0) y aquí muestral (ddof=1). La AUC MEL es sin calibrar en todas las filas.")
    w("")
    w("| Modelo | Res. | Macro-F1 val | Macro-F1 test | Δ | Bal. acc val | Bal. acc test | Δ | AUC MEL val | AUC MEL test | Δ |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    def comp_row(name, res, d):
        cells = []
        for k in ("macro_f1", "balanced_accuracy", "mel_auc"):
            cells += [ms(d["val"][k]), ms(d["test"][k]), sd(d["test"][k]["mean"] - d["val"][k]["mean"])]
        w(f"| {name} | {res} | " + " | ".join(cells) + " |")

    for arch in sorted(ARCHS, key=lambda a: -v2[a]["test"]["macro_f1"]["mean"]):
        comp_row(("**" + V2_LABEL[arch] + "**") if arch == sel["winner"] else V2_LABEL[arch], "384", v2[arch])
    for arch in V1_ARCHS:
        comp_row(V1_LABEL[arch], "224", v1[arch])
    w("")
    w("| Modelo | Res. | Accuracy val | Accuracy test | Weighted-F1 test | Sens. MEL test | Esp. MEL test | AUC macro test |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|")
    for arch in sorted(ARCHS, key=lambda a: -v2[a]["test"]["macro_f1"]["mean"]):
        d = v2[arch]
        w(f"| {V2_LABEL[arch]} | 384 | {ms(d['val']['accuracy'])} | {ms(d['test']['accuracy'])} | "
          f"{ms(d['test']['weighted_f1'])} | {ms(d['test']['mel_sensitivity'])} | {ms(d['test']['mel_specificity'])} | "
          f"{ms(d['test']['macro_auc_ovr'])} |")
    for arch in V1_ARCHS:
        d = v1[arch]
        w(f"| {V1_LABEL[arch]} | 224 | {ms(d['val']['accuracy'])} | {ms(d['test']['accuracy'])} | "
          f"{ms(d['test']['weighted_f1'])} | {ms(d['test']['mel_sensitivity'])} | {ms(d['test']['mel_specificity'])} | "
          f"{ms(d['test']['macro_auc_ovr'])} |")
    w("")
    w("### 5.1 Las 3 arquitecturas a 384 px en los puntos de operación (test, media ± desviación, cada semilla con su T y su t)")
    w("")
    w("| Arquitectura | Punto | Accuracy | Balanced acc | Macro-F1 | Sens. MEL | Esp. MEL | Prec. MEL |")
    w("|---|---|---:|---:|---:|---:|---:|---:|")
    for arch in ARCHS:
        for mode in MODES:
            a = by_arch[arch][mode]
            if not a.get("applies"):
                w(f"| {V2_LABEL[arch]} | {MODE_LABEL[mode]} | no aplica en {3 - a['n_runs']} semilla(s) | | | | | |")
                continue
            w(f"| {V2_LABEL[arch]} | {MODE_LABEL[mode]} | {ms(a['accuracy'])} | {ms(a['balanced_accuracy'])} | "
              f"{ms(a['macro_f1'])} | {ms(a['mel_sensitivity'])} | {ms(a['mel_specificity'])} | {ms(a['mel_precision'])} |")
    w("")

    # 7. Modelo desplegable
    w(f"## 6. Modelo seleccionado y desplegable: {V2_LABEL[dep['arch']]}, semilla {dep['seed']}, T = {dep['T']:.4f}")
    w("")
    w("### 6.1 Puntos de operación preregistrados (fijados en val calibrado)")
    w("")
    w("| Punto | Umbral `t` | Regla en val | Nota |")
    w("|---|---:|---|---|")
    bal = dop["equilibrado"]
    if bal["status"] == "intervalo":
        note = (f"intervalo [{bal['interval'][0]:.2f}, {bal['interval'][1]:.2f}] ({bal['interval_points']} puntos)"
                + ("; **toca el límite 0.01**" if bal["touches_lower_bound"] else ""))
    else:
        fr = bal["frontier"]["max_criteria"]
        note = (f"sin intervalo que cumpla el gate en val → `argmax`; frontera: t = {fr['t']:.2f} cumple "
                f"{fr['n_criteria']}/4 (falla {', '.join(bal['frontier']['failing_at_max_criteria'])})")
    w(f"| Equilibrado | {tstr(bal['t'])} | intervalo contiguo que cumple el gate; punto medio | {note} |")
    hs = dop["alta_sensibilidad"]
    w(f"| Alta sensibilidad | {tstr(hs['t'])} | t más alto con sens. MEL ≥ 0.80 | "
      f"{'alcanzado' if hs['status'] == 'alcanzado' else 'no alcanzado (máx. ' + f4(hs.get('max_sensitivity_in_grid')) + ')'} |")
    yd = dop["youden"]
    w(f"| Youden | {tstr(yd['t'])} | max J (rejilla 0.001) | J val = {yd['J']:.4f} |")
    w("")

    w("### 6.2 Métricas en test con IC 95% (bootstrap, 1000 remuestreos, semilla 42)")
    w("")
    ci = dep["bootstrap"]["ci95"]
    modes_ok = [m for m in MODES if dep["metrics"][m].get("applies")]
    w("| Métrica | " + " | ".join(f"{MODE_LABEL[m]}" + (f" (t = {tstr(dep['metrics'][m]['threshold'])})"
                                                         if dep['metrics'][m].get('threshold') is not None else "")
                                     for m in modes_ok) + " |")
    w("|---|" + "---:|" * len(modes_ok))
    for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "mel_sensitivity", "mel_specificity",
              "mel_precision", "mel_auc", "mel_auc_raw", "macro_auc_ovr"):
        cells = []
        for m in modes_ok:
            v = dep["metrics"][m][k]
            c = ci[m].get(k)
            cells.append(f"{v:.4f} [{c[0]:.4f}, {c[1]:.4f}]" if c else f"{v:.4f}")
        w(f"| {METRIC_LABEL[k]} | " + " | ".join(cells) + " |")
    w("")
    w("Las métricas se calculan sobre las probabilidades calibradas (T del preregistro); la AUC MEL calibrada "
      "es la del modelo desplegado y la AUC sin calibrar se muestra como referencia (ver sección 8).")
    w("")
    w("Val (mismo modelo, val re-predicho y calibrado) como referencia:")
    w("")
    w("| Métrica | " + " | ".join(MODE_LABEL[m] for m in modes_ok) + " |")
    w("|---|" + "---:|" * len(modes_ok))
    val_by_mode = {"argmax": dop["argmax_metrics"]}
    for m in ("equilibrado", "alta_sensibilidad", "youden"):
        val_by_mode[m] = dop[m]["metrics"]
    for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "mel_sensitivity", "mel_specificity",
              "mel_precision"):
        w(f"| {METRIC_LABEL[k]} | " + " | ".join(f4(val_by_mode[m][k]) if val_by_mode[m] else "—" for m in modes_ok) + " |")
    w("")

    w("### 6.3 Gate en test, criterio por criterio")
    w("")
    w("| Criterio | Umbral | " + " | ".join(MODE_LABEL[m] for m in modes_ok) + " |")
    w("|---|---:|" + ":---:|" * len(modes_ok))
    for c, v in GATE.items():
        cells = []
        for m in modes_ok:
            val = dep["metrics"][m][c]
            cells.append(f"{val:.4f} {'✓' if val >= v else '✗'}")
        w(f"| {METRIC_LABEL[c]} | ≥ {v:.2f} | " + " | ".join(cells) + " |")
    allp = {m: all(dep["metrics"][m][c] >= v for c, v in GATE.items()) for m in modes_ok}
    w("| **Gate completo** | | " + " | ".join("**✓**" if allp[m] else "**✗**" for m in modes_ok) + " |")
    w("")

    w("### 6.4 F1 por clase en test")
    w("")
    w("| Clase | Soporte test | " + " | ".join(MODE_LABEL[m] for m in modes_ok) + " |")
    w("|---|---:|" + "---:|" * len(modes_ok))
    for c in CLASS_ORDER:
        sup = dep["metrics"]["argmax"]["per_class"][c]["support"]
        w(f"| `{c}` | {sup} | " + " | ".join(f"{dep['metrics'][m]['per_class'][c]['f1']:.4f}" for m in modes_ok) + " |")
    w("")

    def cm_tables(mode: str):
        m = dep["metrics"][mode]
        cm = np.asarray(m["confusion_matrix"])
        cmn = np.asarray(m["confusion_matrix_normalized"])
        hdr = "| Real \\ Predicho | " + " | ".join(f"`{c}`" for c in CLASS_ORDER) + " |"
        sep = "|---|" + "---:|" * len(CLASS_ORDER)
        w(f"**Conteos — {MODE_LABEL[mode]}" + (f" (t = {tstr(m['threshold'])})" if m.get("threshold") is not None else "") + "**")
        w("")
        w(hdr); w(sep)
        for i, c in enumerate(CLASS_ORDER):
            w(f"| `{c}` | " + " | ".join((f"**{cm[i, j]}**" if i == j else str(cm[i, j])) for j in range(len(CLASS_ORDER))) + " |")
        w("")
        w(f"**Normalizada por fila (recall) — {MODE_LABEL[mode]}**")
        w("")
        w(hdr); w(sep)
        for i, c in enumerate(CLASS_ORDER):
            w(f"| `{c}` | " + " | ".join((f"**{cmn[i, j]:.3f}**" if i == j else f"{cmn[i, j]:.3f}") for j in range(len(CLASS_ORDER))) + " |")
        w("")

    w("### 6.5 Matrices de confusión en test")
    w("")
    cm_modes = ["argmax"] + (["equilibrado"] if dep["metrics"]["equilibrado"].get("threshold") is not None else [])
    for mode in cm_modes:
        cm_tables(mode)
    w("Las matrices de los cuatro modos están en `docs/resultados/fase_e2/deployable_test_cm_*.csv`.")
    w("")

    # 8. Figura
    w("## 7. Curva ROC de MEL del modelo desplegable (test)")
    w("")
    w("![ROC MEL en test con los tres puntos de operación](fase_e2/roc_mel.png)")
    w("")

    # Calibración
    w("## 8. Temperaturas por corrida (ajustadas en val re-predicho)")
    w("")
    w("| Corrida | T | NLL val antes | NLL val después | `argmax` sin cambios | ΔAUC MEL val (cal − raw) |")
    w("|---|---:|---:|---:|---:|---:|")
    for k, c in prereg["calibration"].items():
        w(f"| `{k}` | {c['T']:.4f} | {c['nll_before']:.4f} | {c['nll_after']:.4f} | {c['argmax_unchanged']:,}/{c['n']:,} | "
          f"{c['mel_auc_delta']:+.5f} |")
    w("")
    w("La temperatura no cambia el `argmax` (dividir los logits por T > 0 conserva el orden dentro de cada imagen). "
      "Con 7 clases, la AUC MEL puede variar ligeramente: p_mel calibrada = p_mel^(1/T) / Σ_c p_c^(1/T) no es una "
      "función monótona de p_mel entre imágenes, porque el denominador depende de las otras clases. La variación "
      "observada se registra en la última columna. En el caso binario la AUC es exactamente invariante.")
    w("")

    # 9. Limitaciones
    w("## 9. Limitaciones")
    w("")
    w("- **Segundo uso del test B.** El test ya se había abierto en la Fase E de `main_v1`. Aunque esta "
      "selección se hizo solo en val, la decisión de explorar 384 px se tomó después de conocer el resultado "
      "a 224 px en test, así que estas cifras no son una estimación totalmente ciega.")
    w("- **Una sola partición agrupada** (`ham10000_grouped_seed42.csv`): la variabilidad por partición no está medida; "
      "las desviaciones solo reflejan la semilla de entrenamiento.")
    w("- **Clases con pocos casos en test:** `df` (17), `vasc` (20) y `akiec` (46). Un solo acierto o error mueve "
      "el F1 de esas clases varios puntos y, con ello, la Macro-F1. Los IC 95% lo reflejan.")
    w("- **Caída val→test:** ya se observó en `main_v1` (balanced accuracy y Macro-F1 bajaron 0.07–0.11). "
      "La sección 5 muestra la caída correspondiente a 384 px.")
    touch = [k for k, op in prereg["operating_points"].items() if op["equilibrado"]["touches_lower_bound"]]
    noint = [k for k, op in prereg["operating_points"].items() if op["equilibrado"]["status"] != "intervalo"]
    w("- **Temperatura y umbrales fijados en val:** su comportamiento en test es una prueba de transferencia, "
      "no un ajuste. Los umbrales MEL son bajos (alta sensibilidad: "
      + ", ".join(sorted({tstr(op["alta_sensibilidad"]["t"]) for op in prereg["operating_points"].values()
                          if op["alta_sensibilidad"]["t"] is not None}, key=float))
      + ") porque T ≈ 2.6–3.8 suaviza mucho las probabilidades. "
      + ("Ningún intervalo equilibrado tocó el límite 0.01. " if not touch else
         f"Intervalos que tocan 0.01: {', '.join(touch)}. ")
      + (f"Sin intervalo equilibrado en val (se usa `argmax`): {', '.join('`' + k + '`' for k in noint)}." if noint else ""))
    w("- **Solo HAM10000:** no hay validación externa (otros dermatoscopios, poblaciones o centros).")
    w("")
    w("## Historial de cambios")
    w(f"- **{done['completed_at'][:10]}:** Generado por `training/scripts/report_phase_e2.py` (Adenda v7.0 §4).")
    w("")
    return "\n".join(L)


def main() -> int:
    md = generate_report()
    REPORT_MD.write_text(md, encoding="utf-8")
    roc_figure(_load("preregistro.json"), _load("deployable_test_summary.json"), ROC_PNG)
    print(f"Escrito {REPORT_MD} y {ROC_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
