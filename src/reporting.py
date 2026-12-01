"""EDA sobre entrenamiento, figuras de resultados y reporte técnico (Markdown + PDF)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import CATEGORICAL, FAMILY, LABEL, NUMERIC, ROOT, get_splits, load_split, log, write_json

FIG = ROOT / "reports" / "figures"
RESULTS = ROOT / "results"
RESULT_FIGURES = ("confusion", "roc_pr", "comparacion", "train_val_test", "importancia", "umbral", "familias", "multiclase")
C_NORMAL, C_ATTACK, C_NEUTRAL = "#1f8a8a", "#d9480f", "#5c6b7a"   # teal = normal, ámbar-rojo = ataque
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.titlesize": 10, "axes.titleweight": "bold"})


def _save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


# ============================================================================ EDA

def run_eda(cfg: dict) -> None:
    """EDA interpretativa. Usa solo el CSV training; las distribuciones, solo su parte de desarrollo."""
    train = load_split(cfg, "train")
    dev = train.iloc[get_splits(cfg, train)["dev"]]
    atk, nor = dev[dev[LABEL] == 1], dev[dev[LABEL] == 0]

    # 1. Balance de clases y familias (conteos del CSV training completo).
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [1, 2.4]})
    counts = train[LABEL].value_counts().sort_index()
    ax[0].bar(["Normal (0)", "Ataque (1)"], counts.values, color=[C_NORMAL, C_ATTACK])
    for i, v in enumerate(counts.values):
        ax[0].text(i, v, f"{v:,}\n{v / len(train):.1%}", ha="center", va="bottom", fontsize=8)
    ax[0].set(title="Clases (training)", ylabel="registros", ylim=(0, counts.max() * 1.2))
    fam = train[FAMILY].value_counts()
    ax[1].barh(fam.index[::-1], fam.values[::-1],
               color=[C_NORMAL if f == "Normal" else C_ATTACK for f in fam.index[::-1]])
    for i, v in enumerate(fam.values[::-1]):
        ax[1].text(v * 1.08, i, f"{v:,}", va="center", fontsize=8)
    ax[1].set(xscale="log", title="Familias (escala logarítmica)", xlabel="registros", xlim=(50, fam.max() * 4))
    _save(fig, "eda_balance.png")

    # 2. Faltantes y ceros: no hay faltantes; muchos ceros son estructurales (p. ej. TCP en flujos UDP).
    zeros = (dev[NUMERIC] == 0).mean().sort_values()
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.bar(zeros.index, zeros.values, color=C_NEUTRAL)
    ax.set(title=f"Faltantes: {int(train.isna().sum().sum())} en todo el archivo. Proporción de ceros por variable numérica",
           ylabel="proporción de ceros", ylim=(0, 1))
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    _save(fig, "eda_faltantes_ceros.png")

    # 3. Distribuciones numéricas por clase (log1p: colas muy largas).
    rho_y = dev[NUMERIC].corrwith(dev[LABEL], method="spearman").sort_values(key=np.abs, ascending=False)
    show = list(rho_y.index[:12])
    fig, axes = plt.subplots(3, 4, figsize=(10, 6))
    for a, col in zip(axes.ravel(), show):
        bins = np.linspace(0, np.log1p(dev[col].max()), 40)
        a.hist(np.log1p(nor[col]), bins=bins, color=C_NORMAL, alpha=0.6, density=True, label="Normal")
        a.hist(np.log1p(atk[col]), bins=bins, color=C_ATTACK, alpha=0.6, density=True, label="Ataque")
        a.set_title(col, fontsize=8)
        a.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Distribución de log(1+x) por clase: 12 numéricas más asociadas al objetivo (desarrollo)", fontsize=10)
    _save(fig, "eda_distribuciones.png")

    # 4. Categorías frecuentes y su proporción de ataque.
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for a, col in zip(axes, CATEGORICAL):
        g = dev.groupby(col)[LABEL].agg(["size", "mean"]).sort_values("size", ascending=False).head(8)[::-1]
        bars = a.barh(g.index.astype(str), g["size"], color=plt.cm.RdYlBu_r(g["mean"]))
        for b, m in zip(bars, g["mean"]):
            a.text(b.get_width() * 1.1, b.get_y() + b.get_height() / 2, f"{m:.0%} atq.", va="center", fontsize=7)
        a.set(xscale="log", title=f"{col} ({dev[col].nunique()} categorías)", xlabel="registros",
              xlim=(g["size"].min() * 0.5, g["size"].max() * 30))
    fig.suptitle("Categorías más frecuentes; color y texto = proporción de ataque", fontsize=10)
    _save(fig, "eda_categoricas.png")

    # 5. Correlación de Spearman entre numéricas.
    corr = dev[NUMERIC].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(NUMERIC)), NUMERIC, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(NUMERIC)), NUMERIC, fontsize=6.5)
    ax.grid(False)
    fig.colorbar(im, shrink=0.7, label="ρ de Spearman")
    ax.set_title("Correlación de Spearman entre variables numéricas (desarrollo)")
    _save(fig, "eda_correlacion.png")

    # 6. Relación con el objetivo.
    fig, ax = plt.subplots(figsize=(9, 3.4))
    r = rho_y.sort_values()
    ax.bar(r.index, r.values, color=[C_ATTACK if v > 0 else C_NORMAL for v in r.values])
    ax.set(title="Asociación con el objetivo: ρ de Spearman entre cada numérica y label (no implica causalidad)",
           ylabel="ρ con ataque = 1")
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    _save(fig, "eda_objetivo.png")

    # Resumen numérico: los extremos se cuantifican, no se eliminan.
    q = dev[NUMERIC].quantile([0.25, 0.5, 0.75, 0.99]).T
    iqr = q[0.75] - q[0.25]
    summary = pd.DataFrame({
        "min": dev[NUMERIC].min(), "mediana": q[0.5], "p99": q[0.99], "max": dev[NUMERIC].max(),
        "asimetria": dev[NUMERIC].skew(), "prop_ceros": (dev[NUMERIC] == 0).mean(),
        "prop_fuera_1.5iqr": ((dev[NUMERIC] > q[0.75] + 1.5 * iqr) | (dev[NUMERIC] < q[0.25] - 1.5 * iqr)).mean(),
        "prop_ataque_en_fuera_iqr": [
            dev.loc[(dev[c] > q.loc[c, 0.75] + 1.5 * iqr[c]) | (dev[c] < q.loc[c, 0.25] - 1.5 * iqr[c]), LABEL].mean()
            for c in NUMERIC],
        "rho_spearman_label": rho_y.reindex(NUMERIC),
    })
    summary.round(4).to_csv(RESULTS / "eda_summary.csv", index_label="variable")
    upper = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
    high = upper[upper.abs() >= 0.95].sort_values(key=np.abs, ascending=False)
    write_json(RESULTS / "eda_notes.json", {
        "filas_desarrollo": len(dev), "proporcion_ataque_desarrollo": float(dev[LABEL].mean()),
        "pares_spearman_abs_ge_0.95": [{"a": a, "b": b, "rho": round(float(v), 3)} for (a, b), v in high.items()],
        "variables_asimetria_gt_10": int((summary["asimetria"] > 10).sum()),
        "mediana_prop_fuera_iqr": float(summary["prop_fuera_1.5iqr"].median()),
        "top_asociadas_label": {k: round(float(v), 3) for k, v in rho_y.head(8).items()},
        "categorias_con_menos_de_20": {c: int((dev[c].value_counts() < 20).sum()) for c in CATEGORICAL},
    })
    log.info("EDA: 6 figuras en reports/figures y resumen en results/eda_summary.csv")


# ============================================================================ figuras de resultados

def _load_final() -> dict | None:
    """Resultados finales guardados. Devuelve None si aún no existe la evaluación."""
    fpath = ROOT / "artifacts" / "final" / "frozen.json"
    if not fpath.exists() or not (RESULTS / "metrics_final.csv").exists():
        return None
    frozen = json.loads(fpath.read_text(encoding="utf-8"))
    order = sorted(frozen["modelos"], key=lambda k: -frozen["modelos"][k]["val_ap"])
    # Las predicciones por registro solo sirven para redibujar las figuras res_*.png. No se versionan en Git
    # (results/predictions_*.csv.gz está en .gitignore): sin ellas el reporte se arma con las figuras ya guardadas.
    preds_path, val_path = RESULTS / "predictions_test.csv.gz", RESULTS / "predictions_val_final.csv.gz"
    return {"frozen": frozen, "order": order, "champ": frozen["campeon"],
            "metrics": pd.read_csv(RESULTS / "metrics_final.csv"),
            "preds": pd.read_csv(preds_path) if preds_path.exists() else None,
            "val": pd.read_csv(val_path) if val_path.exists() else None,
            "family": pd.read_csv(RESULTS / "family_detection_test.csv"),
            "perm": pd.read_csv(RESULTS / "permutation_importance_final.csv"),
            # Tabla ya guardada por --stage sensitivity; el reporte no la recalcula (no necesita data/raw).
            "sens": (pd.read_csv(RESULTS / "sensibilidad_coincidencias.csv"),
                     json.loads((RESULTS / "sensibilidad_coincidencias.json").read_text(encoding="utf-8")))
                    if (RESULTS / "sensibilidad_coincidencias.json").exists() else None}


def results_figures(R: dict) -> None:
    from sklearn.metrics import precision_recall_curve, roc_curve
    frozen, order, champ, M = R["frozen"], R["order"], R["champ"], R["metrics"]
    lab = {k: v["etiqueta"] for k, v in frozen["modelos"].items()}
    y = R["preds"][LABEL].to_numpy()
    test = M[(M["split"] == "test") & (M["umbral_tipo"] == "validacion")].set_index("modelo")

    # Matriz de confusión del campeón: absoluta y normalizada por clase real.
    r = test.loc[champ]
    cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for ax, mat, title, f in [(axes[0], cm, "Conteos absolutos", "{:,.0f}"),
                              (axes[1], cm / cm.sum(1, keepdims=True), "Normalizada por clase real", "{:.1%}")]:
        ax.imshow(mat / mat.sum(1, keepdims=True), cmap="GnBu", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f.format(mat[i, j]), ha="center", va="center", fontsize=12, fontweight="bold",
                        color="white" if mat[i, j] / mat[i].sum() > 0.6 else "black")
        ax.set_xticks([0, 1], ["Normal", "Ataque"])
        ax.set_yticks([0, 1], ["Normal", "Ataque"])
        ax.set(xlabel="Predicho", ylabel="Real", title=title)
        ax.grid(False)
    fig.suptitle(f"{lab[champ]} en test, umbral de validación = {r['umbral']:.3f}", fontsize=10)
    _save(fig, "res_confusion.png")

    # ROC y Precision-Recall en test; se guardan también submuestreadas para la app.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    cmap = plt.get_cmap("tab20")
    rows = []
    for i, name in enumerate(order):
        s = R["preds"][f"score_{name}"].to_numpy()
        fpr, tpr, _ = roc_curve(y, s)
        prec, rec, _ = precision_recall_curve(y, s)
        style = dict(color="black", lw=2.4, zorder=5) if name == champ else dict(
            color=C_NEUTRAL if name == "dummy" else cmap(i % 20), lw=1.1, ls=":" if name == "dummy" else "-")
        axes[0].plot(fpr, tpr, label=f"{lab[name]} ({test.loc[name, 'roc_auc']:.4f})", **style)
        axes[1].plot(rec, prec, label=f"{lab[name]} ({test.loc[name, 'average_precision']:.4f})", **style)
        for curve, xs, ys in (("roc", fpr, tpr), ("pr", rec, prec)):
            keep = np.unique(np.linspace(0, len(xs) - 1, 250).astype(int))
            rows.append(pd.DataFrame({"modelo": name, "etiqueta": lab[name], "curva": curve, "x": xs[keep], "y": ys[keep]}))
    axes[0].set(xscale="log", xlim=(1e-3, 1), ylim=(0, 1.01), xlabel="FPR (escala logarítmica)", ylabel="Recall de ataque (TPR)",
                title="ROC en test (AUC entre paréntesis)")
    prev = y.mean()
    axes[1].axhline(prev, color=C_NEUTRAL, ls="--", lw=1)
    axes[1].text(0.02, prev + 0.006, f"prevalencia = {prev:.3f}", fontsize=7, color=C_NEUTRAL)
    axes[1].set(xlim=(0, 1), ylim=(0.5, 1.005), xlabel="Recall de ataque", ylabel="Precisión de ataque",
                title="Precision-Recall en test (AP entre paréntesis)")
    for ax in axes:
        ax.legend(fontsize=6, loc="lower right" if ax is axes[0] else "lower left")
    _save(fig, "res_roc_pr.png")
    pd.concat(rows).round(5).to_csv(RESULTS / "curves_test.csv", index=False)

    # Comparación de métricas en test.
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 4), sharey=True)
    names = order[::-1]
    for ax, (key, title) in zip(axes, [("average_precision", "AP"), ("f1_macro", "F1 macro"),
                                       ("recall_ataque", "Recall de ataque"), ("fpr", "FPR (menor es mejor)")]):
        vals = test.loc[names, key]
        ax.barh([lab[n] for n in names], vals, color=["black" if n == champ else C_NEUTRAL if n == "dummy" else C_NORMAL for n in names])
        for i, v in enumerate(vals):
            ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=6.5)
        ax.set(title=title, xlim=(0, 1.18))
        ax.tick_params(labelsize=7)
    fig.suptitle("Test oficial, umbral elegido en validación (campeón en negro; orden por AP de validación)", fontsize=10)
    _save(fig, "res_comparacion.png")

    # Entrenamiento (resustitución) frente a validación y test.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    sub = M[M["umbral_tipo"] == "validacion"]
    for ax, (key, title) in zip(axes, [("f1_macro", "F1 macro"), ("average_precision", "AP")]):
        for split, color, marker, name in [("ajuste_resustitucion", C_NEUTRAL, "o", "Entrenamiento (resustitución)"),
                                           ("validacion", C_NORMAL, "s", "Validación"), ("test", C_ATTACK, "D", "Test")]:
            v = sub[sub["split"] == split].set_index("modelo").loc[names, key]
            ax.scatter(v, [lab[n] for n in names], color=color, marker=marker, s=28, label=name, zorder=3)
        ax.set(title=title, xlim=(0.6 if key == "average_precision" else 0.3, 1.01))
        ax.tick_params(labelsize=7)
    axes[0].legend(fontsize=7, loc="lower left")
    _save(fig, "res_train_val_test.png")

    # Importancia por permutación (validación).
    top = R["perm"].head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(top["variable"], top["caida_ap_media"], xerr=top["caida_ap_desv"], color=C_NORMAL)
    ax.set(title=f"Importancia por permutación en validación ({lab[champ]})", xlabel="caída de AP al permutar la variable")
    _save(fig, "res_importancia.png")

    # Efecto del umbral en validación (campeón).
    yv, sv = R["val"][LABEL].to_numpy(), R["val"][f"score_{champ}"].to_numpy()
    info = frozen["modelos"][champ]
    grid = np.unique(np.quantile(sv, np.linspace(0.005, 0.995, 200)))
    P, N = yv.sum(), (1 - yv).sum()
    tp = np.array([(sv[yv == 1] >= t).sum() for t in grid])
    fp = np.array([(sv[yv == 0] >= t).sum() for t in grid])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(grid, tp / P, color=C_ATTACK, label="Recall de ataque")
    ax.plot(grid, tp / np.maximum(tp + fp, 1), color="black", label="Precisión de ataque")
    ax.plot(grid, 2 * tp / (2 * tp + fp + P - tp), color="#7048e8", label="F1 de ataque")
    ax.plot(grid, fp / N, color=C_NORMAL, label="FPR")
    ax.axvline(info["umbral_validacion"], color="black", ls="--", lw=1)
    ax.axvline(info["umbral_estandar"], color=C_NEUTRAL, ls=":", lw=1)
    ax.text(info["umbral_validacion"], 1.02, f"elegido {info['umbral_validacion']:.3f}", ha="center", fontsize=7)
    ax.text(info["umbral_estandar"], 1.07, f"estándar {info['umbral_estandar']:.1f}", ha="center", fontsize=7, color=C_NEUTRAL)
    ax.set(xlabel=f"umbral sobre {info['tipo_score']}", ylim=(0, 1.12), title=f"Efecto del umbral en validación ({lab[champ]})")
    ax.legend(fontsize=7, loc="center left")
    _save(fig, "res_umbral.png")

    # Detección por familia (campeón, test).
    f = R["family"][R["family"]["modelo"] == champ].sort_values("tasa_deteccion")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh([f"{a} (n={n:,})" for a, n in zip(f["familia"], f["soporte"])], f["tasa_deteccion"],
            color=[C_NORMAL if a == "Normal" else C_ATTACK for a in f["familia"]])
    for i, v in enumerate(f["tasa_deteccion"]):
        ax.text(v + 0.01, i, f"{v:.1%}", va="center", fontsize=7.5)
    ax.set(xlim=(0, 1.12), xlabel="recall por familia (Normal: especificidad)",
           title=f"Detección por familia en test ({lab[champ]}, umbral de validación)")
    _save(fig, "res_familias.png")

    mc_path = RESULTS / "metrics_multiclass.json"
    if mc_path.exists():
        mc = json.loads(mc_path.read_text(encoding="utf-8"))
        res = mc["modelos"][mc["campeon"]]["test"]
        cm = np.array(res["matriz_confusion"], dtype=float)
        cmn = cm / cm.sum(1, keepdims=True)
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.imshow(cmn, cmap="GnBu", vmin=0, vmax=1)
        for i in range(len(cm)):
            for j in range(len(cm)):
                if cmn[i, j] >= 0.005:
                    ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if cmn[i, j] > 0.6 else "black")
        ax.set_xticks(range(len(cm)), res["clases"], rotation=45, ha="right")
        ax.set_yticks(range(len(cm)), [f"{c} (n={int(n):,})" for c, n in zip(res["clases"], cm.sum(1))])
        ax.set(xlabel="Predicho", ylabel="Real", title="Multiclase en test: matriz normalizada por clase real")
        ax.grid(False)
        _save(fig, "res_multiclase.png")


# ============================================================================ Markdown -> PDF

def _formula_png(tex: str) -> tuple[str, float]:
    """Renderiza una fórmula con mathtext de matplotlib; devuelve ruta y ancho en mm."""
    import hashlib
    out = FIG / "formulas" / f"eq_{hashlib.sha1(tex.encode()).hexdigest()[:10]}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, f"${tex}$", fontsize=11)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    w_px = plt.imread(out).shape[1]
    return str(out), w_px / 300 * 25.4


def markdown_to_pdf(md_path, pdf_path) -> dict:
    """Convierte el subconjunto de Markdown del reporte a PDF con fpdf2.

    Devuelve {"paginas", "cuerpo" (páginas antes del primer anexo, sin la portada), "indice" [(título, página)]}.
    """
    import re
    from pathlib import Path

    from fpdf import FPDF
    from fpdf.fonts import FontFace

    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"

    class PDF(FPDF):
        def footer(self):
            if self.page_no() > 1:
                self.set_y(-12)
                self.set_font("dv", size=7.5)
                self.set_text_color(110)
                self.cell(0, 6, f"Sentinel · detección de intrusiones con UNSW-NB15 · {self.page_no()}", align="C")
                self.set_text_color(0)

    pdf = PDF(format="Letter")
    pdf.set_margins(20, 18, 20)
    pdf.set_auto_page_break(True, margin=18)
    for style, file in [("", "DejaVuSans.ttf"), ("B", "DejaVuSans-Bold.ttf"), ("I", "DejaVuSans-Oblique.ttf"),
                        ("BI", "DejaVuSans-BoldOblique.ttf")]:
        pdf.add_font("dv", style, str(fonts / file))
    pdf.add_page()
    width = pdf.epw

    def clean(t: str) -> str:
        t = re.sub(r"`([^`]*)`", r"\1", t)
        t = re.sub(r"(?<![\*\w])\*([^\*\n]+)\*(?![\*\w])", r"__\1__", t)   # *cursiva* -> __cursiva__
        return t.replace("--", "‑‑")                              # evita el subrayado de fpdf2

    def para(text: str, size=9.5, style="", indent=0.0, lh=4.7, align="J"):
        pdf.set_font("dv", style, size)
        pdf.set_x(pdf.l_margin + indent)
        pdf.multi_cell(width - indent, lh, clean(text), markdown=True, align=align, new_x="LMARGIN", new_y="NEXT")

    lines = Path(md_path).read_text(encoding="utf-8").split("\n")
    i, buf, widths, aligns, outline = 0, [], None, None, []

    def flush():
        if buf:
            para(" ".join(buf))
            pdf.ln(1.6)
            buf.clear()

    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("<!-- widths:"):
            widths = tuple(float(x) for x in line[12:-3].split(","))
        elif m := re.match(r"<!-- align: ([LCR]+) -->", line):
            aligns = tuple({"L": "LEFT", "C": "CENTER", "R": "RIGHT"}[a] for a in m[1])
        elif m := re.match(r"<!-- space: (\d+) -->", line):
            flush()
            pdf.ln(float(m[1]))
        elif line == "\\newpage":
            flush()
            pdf.add_page()
        elif m := re.match(r"(#{1,3}) (.*)", line):
            flush()
            size, gap = {1: (17, 4), 2: (12.5, 2.2), 3: (10.5, 1.6)}[len(m[1])]
            if pdf.get_y() > pdf.h - 45:       # evita títulos huérfanos al pie
                pdf.add_page()
            pdf.ln(gap)
            outline.append((m[2], pdf.page_no()))
            para(m[2], size=size, style="B", lh=size * 0.48, align="L")
            pdf.ln(gap * 0.6)
        elif m := re.match(r"!\[(.*)\]\((.*?)\)(?:\{w=(\d+)\})?", line):
            flush()
            w = float(m[3] or 170)
            img = ROOT / "reports" / m[2]
            h = w * (lambda a: a.shape[0] / a.shape[1])(plt.imread(img))
            if pdf.get_y() + h + 12 > pdf.h - 18:
                pdf.add_page()
            pdf.image(str(img), x=pdf.l_margin + (width - w) / 2, w=w)
            pdf.ln(1)
            para(m[1], size=8, style="I", lh=3.8, align="C")
            pdf.ln(2)
        elif line.startswith("$$") and line.endswith("$$") and len(line) > 4:
            flush()
            path, w = _formula_png(line[2:-2].strip())
            w = min(w, width)
            pdf.image(path, x=pdf.l_margin + (width - w) / 2, w=w)
            pdf.ln(1.5)
        elif line.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            i -= 1
            rows = [rows[0]] + rows[2:]     # descarta la fila separadora
            pdf.set_font("dv", "", 7.2)
            with pdf.table(col_widths=widths, line_height=3.9, markdown=True, padding=0.8,
                           text_align=aligns or ("LEFT",) + ("CENTER",) * (len(rows[0]) - 1),
                           headings_style=FontFace(emphasis="BOLD", fill_color=(226, 235, 240))) as table:
                for r in rows:
                    row = table.row()
                    for cell in r:
                        row.cell(clean(cell))
            widths = aligns = None
            pdf.ln(2.5)
        elif re.match(r"(- |\d+\. )", line):
            flush()
            mark, text = line.split(" ", 1)
            j = i + 1
            while j < len(lines) and lines[j].startswith("  ") and lines[j].strip():
                text += " " + lines[j].strip()
                j += 1
            i = j - 1
            pdf.set_font("dv", "", 9.5)
            y0 = pdf.get_y()
            if y0 > pdf.h - 24:
                pdf.add_page()
                y0 = pdf.get_y()
            pdf.set_xy(pdf.l_margin + 2, y0)
            pdf.cell(5, 4.7, "•" if mark == "-" else mark)
            pdf.set_xy(pdf.l_margin, y0)
            para(text, indent=7)
            pdf.ln(0.8)
        elif not line.strip():
            flush()
        else:
            buf.append(line.strip())
        i += 1
    flush()
    pdf.output(str(pdf_path))
    annex = [pg for title, pg in outline if title.startswith("Anexo")]
    # Cuerpo = páginas antes del primer anexo, sin contar la portada (página 1 propia).
    return {"paginas": pdf.page_no(), "cuerpo": (annex[0] - 1 if annex else pdf.page_no()) - 1, "indice": outline}


# ============================================================================ reporte

def _n(v, d=4) -> str:
    return "N/A" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def _p(v, d=1) -> str:
    return "N/A" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.{d}f} %"


def _table(header: list[str], rows: list[list], widths: list[float] | None = None, align: str | None = None) -> list[str]:
    """Tabla Markdown. `align`: una letra por columna (L, C, R); por defecto, la primera a la izquierda y el resto centradas."""
    out = [f"<!-- widths: {','.join(str(w) for w in widths)} -->"] if widths else []
    out += [f"<!-- align: {align} -->"] if align else []
    out += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def _params_text(p: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in p.items())


# Diccionario de los 42 predictores, en el orden del archivo. Descripciones traducidas de NUSW-NB15_features.csv
# (diccionario oficial); `rate` no aparece en él. Grupos como en el diccionario, con proto y rate entre las básicas.
DICTIONARY = [
    ("dur", "Básica", "Numérica", "Duración total del flujo (s)"),
    ("proto", "Básica", "Categórica", "Protocolo de transporte (tcp, udp, …; 133 valores)"),
    ("service", "Básica", "Categórica", "Servicio de aplicación (http, ftp, dns, …); «-» si no es un servicio común"),
    ("state", "Básica", "Categórica", "Estado de la conexión según el protocolo (FIN, CON, INT, REQ, …)"),
    ("spkts", "Básica", "Conteo", "Paquetes de origen a destino"),
    ("dpkts", "Básica", "Conteo", "Paquetes de destino a origen"),
    ("sbytes", "Básica", "Conteo", "Bytes de origen a destino"),
    ("dbytes", "Básica", "Conteo", "Bytes de destino a origen"),
    ("rate", "Básica", "Numérica", "Tasa del flujo; no descrita en el diccionario oficial"),
    ("sttl", "Básica", "Numérica", "Time to live (TTL) de origen a destino"),
    ("dttl", "Básica", "Numérica", "Time to live (TTL) de destino a origen"),
    ("sload", "Básica", "Numérica", "Carga del origen (bits por segundo)"),
    ("dload", "Básica", "Numérica", "Carga del destino (bits por segundo)"),
    ("sloss", "Básica", "Conteo", "Paquetes del origen retransmitidos o descartados"),
    ("dloss", "Básica", "Conteo", "Paquetes del destino retransmitidos o descartados"),
    ("sinpkt", "Tiempo", "Numérica", "Tiempo entre llegadas de paquetes del origen (ms)"),
    ("dinpkt", "Tiempo", "Numérica", "Tiempo entre llegadas de paquetes del destino (ms)"),
    ("sjit", "Tiempo", "Numérica", "Jitter del origen (ms)"),
    ("djit", "Tiempo", "Numérica", "Jitter del destino (ms)"),
    ("swin", "Contenido", "Numérica", "Ventana TCP anunciada por el origen"),
    ("stcpb", "Contenido", "Numérica", "Número de secuencia TCP base del origen"),
    ("dtcpb", "Contenido", "Numérica", "Número de secuencia TCP base del destino"),
    ("dwin", "Contenido", "Numérica", "Ventana TCP anunciada por el destino"),
    ("tcprtt", "Tiempo", "Numérica", "Tiempo de ida y vuelta del establecimiento TCP (synack + ackdat)"),
    ("synack", "Tiempo", "Numérica", "Tiempo entre los paquetes SYN y SYN-ACK"),
    ("ackdat", "Tiempo", "Numérica", "Tiempo entre los paquetes SYN-ACK y ACK"),
    ("smean", "Contenido", "Numérica", "Tamaño medio de los paquetes enviados por el origen"),
    ("dmean", "Contenido", "Numérica", "Tamaño medio de los paquetes enviados por el destino"),
    ("trans_depth", "Contenido", "Conteo", "Profundidad de la transacción HTTP en la conexión (pipelining)"),
    ("response_body_len", "Contenido", "Conteo", "Tamaño sin comprimir del contenido que devuelve el servidor HTTP"),
    ("ct_srv_src", "Conexión", "Conteo", "Conexiones con el mismo servicio y origen entre las últimas 100"),
    ("ct_state_ttl", "Conexión", "Conteo", "Indicador por estado según rangos de TTL de origen y destino"),
    ("ct_dst_ltm", "Conexión", "Conteo", "Conexiones al mismo destino entre las últimas 100"),
    ("ct_src_dport_ltm", "Conexión", "Conteo", "Conexiones con el mismo origen y puerto de destino entre las últimas 100"),
    ("ct_dst_sport_ltm", "Conexión", "Conteo", "Conexiones con el mismo destino y puerto de origen entre las últimas 100"),
    ("ct_dst_src_ltm", "Conexión", "Conteo", "Conexiones con el mismo origen y destino entre las últimas 100"),
    ("is_ftp_login", "Conexión", "Binaria*", "1 si la sesión FTP se abrió con usuario y contraseña (*toma también 2 y 4)"),
    ("ct_ftp_cmd", "Conexión", "Conteo", "Flujos con un comando en la sesión FTP"),
    ("ct_flw_http_mthd", "Conexión", "Conteo", "Flujos con métodos HTTP como GET o POST"),
    ("ct_src_ltm", "Conexión", "Conteo", "Conexiones desde el mismo origen entre las últimas 100"),
    ("ct_srv_dst", "Conexión", "Conteo", "Conexiones con el mismo servicio y destino entre las últimas 100"),
    ("is_sm_ips_ports", "Conexión", "Binaria", "1 si origen y destino tienen la misma IP y el mismo puerto"),
]
EXCLUDED_COLUMNS = [
    ("id", "Identificador", "Número de fila. Excluido: el archivo está ordenado por clase y por sí solo da AUC 0.95"),
    ("attack_cat", "Categórica", "Familia de ataque (9 familias y Normal). Objetivo de la extensión multiclase"),
    ("label", "Binaria", "Objetivo: 0 = normal, 1 = ataque"),
]


def _dictionary_annex() -> list[str]:
    from .data import PREDICTORS
    assert [v for v, *_ in DICTIONARY] == PREDICTORS, "el diccionario del reporte no coincide con el esquema de predictores"
    L = ["## Anexo G. Diccionario de variables"]
    L += _table(["Variable", "Grupo", "Tipo", "Descripción"],
                [[f"`{v}`", g, t, d] for v, g, t, d in DICTIONARY], [1.6, 0.9, 0.9, 4.6], align="LLLL")
    add_rows = _table(["Columna", "Tipo", "Uso"], [[f"`{v}`", t, d] for v, t, d in EXCLUDED_COLUMNS], [1.4, 1.1, 5.5], align="LLL")
    plural = {"Básica": "básicas", "Contenido": "de contenido", "Tiempo": "de tiempo", "Conexión": "de conexión"}
    groups = [f"{n} {plural[g]}" for g, n in pd.Series([g for _, g, *_ in DICTIONARY]).value_counts().items()]
    L.append(f"Tabla G1. Los {len(DICTIONARY)} predictores, en el orden del archivo: "
             + ", ".join(groups[:-1]) + f" y {groups[-1]}"
             + ". Descripciones traducidas del diccionario oficial (`NUSW-NB15_features.csv`); los grupos siguen ese diccionario. "
               "«Conteo» = entero no negativo; las 39 numéricas se transforman con log(1+x) y se estandarizan para los modelos "
               "sensibles a la escala (sección 3).")
    L.append("")
    L += add_rows
    L.append("Tabla G2. Columnas del archivo que no son predictores.")
    L.append("")
    return L


def _train_metrics_annex(order: list[str], get, star) -> list[str]:
    cols = ("accuracy", "precision_ataque", "recall_ataque", "f1_ataque", "f1_macro", "f1_weighted", "roc_auc",
            "average_precision", "fpr")
    header = ["Modelo", "Acc.", "Prec.", "Recall", "F1 ataque", "F1 macro", "F1 pond.", "AUC", "AP", "FPR"]
    widths = [2.3, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    L = ["## Anexo H. Métricas en entrenamiento y validación"]
    for tag, split, caption in (
            ("H1", "ajuste_resustitucion", "Entrenamiento (resustitución): cada modelo congelado evaluado sobre las {n:,} filas de "
                                           "desarrollo con las que se ajustó."),
            ("H2", "validacion", "Validación de decisión ({n:,} filas), donde se eligieron campeón y umbrales.")):
        L += _table(header, [[star(k)] + [_n(get(k, split)[c]) for c in cols] for k in order], widths)
        L.append(f"Tabla {tag}. " + caption.format(n=int(get(order[0], split)["n"]))
                 + " Umbral elegido en validación para cada modelo; mismas columnas que la tabla 4 (prueba).")
        L.append("")
    memo = [k for k in order if get(k, "ajuste_resustitucion")["f1_macro"] >= 0.98]
    lab = lambda k: star(k).replace("**", "")
    L.append(", ".join(lab(k) for k in memo[:-1]) + f" y {lab(memo[-1])} casi memorizan el desarrollo (F1 macro ≥ 0.98 en "
             "resustitución). Por eso los modelos se comparan con validación cruzada, validación y prueba, nunca con estas cifras; "
             "la diferencia entre resustitución y prueba de cada modelo está en la tabla 6 y la figura E3.")
    L.append("")
    return L


# Datos de portada: se escriben en configs/default.yaml (bloque `portada`) y se regenera con --stage report.
COVER_FIELDS = [("Integrantes", "integrantes", "nombres completos, máximo cuatro"),
                ("Curso y grupo", "curso_y_grupo", "materia y grupo"),
                ("Profesora", "profesora", "nombre de la profesora"),
                ("Fecha de entrega", "fecha_de_entrega", "fecha de entrega")]
COVER_OPTIONAL = {"fecha_de_entrega"}   # si está vacía, la fila se omite de la portada en lugar de pedir completarla


def _cover_rows(cover: dict) -> list[tuple[str, str, str]]:
    return [f for f in COVER_FIELDS if cover.get(f[1]) or f[1] not in COVER_OPTIONAL]


def build_markdown(cfg: dict, R: dict | None) -> str:
    """Compone el reporte a partir de archivos de resultados reales. Sin resultados, marca borrador."""
    audit = json.loads((RESULTS / "audit.json").read_text(encoding="utf-8"))
    eda = json.loads((RESULTS / "eda_notes.json").read_text(encoding="utf-8"))
    tr, te, bt = audit["particiones"]["train"], audit["particiones"]["test"], audit["entre_particiones"]
    L: list[str] = []
    add = L.append

    # ------------------------------------------------------------------ portada
    add("<!-- space: 45 -->")
    add("# Sentinel: detección de intrusiones en tráfico de red con UNSW-NB15")
    add("**Proyecto final de Aprendizaje de Máquina · Clasificación supervisada**")
    add("")
    add("Licenciatura en Ciencia de Datos, UNAM")
    add("")
    add("<!-- space: 30 -->")
    cover = cfg.get("portada") or {}
    L += _table(["Campo", "Dato"], [[name, cover.get(key) or f"**[COMPLETAR: {hint}]**"] for name, key, hint in _cover_rows(cover)],
                [1, 3], align="LL")
    if R is None:
        add("**BORRADOR. Los resultados finales están pendientes: faltan las etapas `tune`, `freeze` y `evaluate`. "
            "Este documento solo describe datos y metodología.**")
        add("")
    add("\\newpage")
    add("## Resumen ejecutivo")
    if R is not None:
        fz, M, champ = R["frozen"], R["metrics"], R["champ"]
        info = fz["modelos"][champ]
        lab = {k: v["etiqueta"] for k, v in fz["modelos"].items()}
        get = lambda model, split, kind="validacion": M[(M["modelo"] == model) & (M["split"] == split) & (M["umbral_tipo"] == kind)].iloc[0]
        ct, cs, cd = get(champ, "test"), get(champ, "test", "estandar"), get("dummy", "test")
        n_models = len([k for k in fz["modelos"] if k != "dummy"])
        add(f"Se entrenaron y compararon **{n_models} clasificadores** (más un baseline) para distinguir tráfico normal de ataques en "
            f"las particiones oficiales de UNSW-NB15 ({tr['filas']:,} registros de entrenamiento y {te['filas']:,} de prueba, "
            f"{audit['esquema_predictores']['n']} predictores). Todos se ajustaron con validación cruzada sobre los mismos "
            f"{cfg['profiles']['final']['folds']} folds, agrupados para que los registros duplicados no crucen particiones. El modelo y "
            "su umbral se eligieron en un conjunto de validación y se congelaron antes de evaluar una sola vez en el conjunto de prueba.")
        add("")
        add(f"El modelo elegido es **{info['etiqueta']}**. En prueba obtiene AP = {_n(ct['average_precision'])}, ROC-AUC = "
            f"{_n(ct['roc_auc'])}, F1 macro = {_n(ct['f1_macro'])} y accuracy = {_n(ct['accuracy'])}; detecta el "
            f"{_p(ct['recall_ataque'])} de los ataques con {_p(ct['fpr'])} de falsas alarmas sobre el tráfico normal. "
            f"El baseline que siempre predice la clase mayoritaria tiene accuracy {_n(cd['accuracy'])} y F1 macro {_n(cd['f1_macro'])}.")
        add("")
    add("Tres hallazgos metodológicos condicionan la lectura de los resultados: en entrenamiento los ataques son mayoría "
        f"({_p(tr['proporcion_ataque'])}), así que la clase difícil es la normal; {tr['duplicados']['filas_con_predictores_repetidos']:,} "
        f"filas de entrenamiento repiten predictores; y {bt['filas_test_con_predictores_en_train']:,} filas de prueba "
        f"({_p(bt['proporcion_test_con_coincidencia'])}) coinciden en sus 42 predictores con alguna fila del CSV de entrenamiento. "
        "Es un benchmark de laboratorio de 2015: los resultados no demuestran protección de redes actuales.")
    add("")

    # ------------------------------------------------------------------ 1. problema
    add("## 1. Problema y objetivos")
    add("Un sistema de detección de intrusiones (IDS) examina el tráfico de red y avisa cuando algo parece un ataque. Sus dos "
        "errores cuestan distinto: un ataque no detectado es un riesgo, y una falsa alarma consume tiempo de quien la revisa. "
        "Por eso no basta con medir cuántos registros se clasifican bien; hay que ver ambos errores por separado y cómo cambian "
        "al mover el umbral de decisión.")
    add("")
    add("**Pregunta principal.** ¿Cómo influyen la familia de clasificador, el tratamiento del desbalance y el umbral de decisión "
        "en la detección de ataques y la tasa de falsas alarmas en UNSW-NB15?")
    add("")
    add("**Pregunta complementaria.** ¿Qué características contribuyen más a la clasificación y qué familias de ataque son más "
        "difíciles de detectar?")
    add("")
    add("El experimento principal es binario (normal = 0, ataque = 1). Como extensión se clasifica la familia de ataque (10 clases). "
        "Queda fuera del alcance capturar tráfico real, detectar ataques no representados en los datos o bloquear conexiones.")
    add("")

    # ------------------------------------------------------------------ 2. datos
    add("## 2. Datos")
    add("**Fuente.** UNSW-NB15 (Moustafa y Slay, 2015) se generó en el Cyber Range Lab de UNSW Canberra mezclando tráfico normal "
        "con ataques sintéticos de nueve familias. La fuente oficial publica una partición de entrenamiento y otra de prueba, de "
        "uso académico libre. Se usaron tal cual; sus hashes SHA-256 están en `results/data_manifest.json`.")
    add("")
    L += _table(["Partición", "Filas", "Columnas", "Ataque", "Filas con predictores repetidos", "Grupos con etiqueta en conflicto"],
                [[n, f"{a['filas']:,}", a["columnas"], _p(a["proporcion_ataque"]), f"{a['duplicados']['filas_con_predictores_repetidos']:,}",
                  a["duplicados"]["grupos_con_conflicto_de_label"]] for n, a in (("Entrenamiento", tr), ("Prueba", te))],
                [1.4, 1, 1, 1, 1.8, 1.8])
    add(f"**Predictores.** Cada registro describe un flujo de red con {audit['esquema_predictores']['n']} variables: "
        f"{audit['esquema_predictores']['numericas']} numéricas (duración, bytes, paquetes, TTL, carga, jitter, ventanas TCP y conteos "
        "de conexiones recientes) y 3 categóricas (`proto`, `service`, `state`). El diccionario oficial describe 49 variables de la "
        "versión completa; las particiones omiten direcciones IP, puertos y marcas de tiempo. Se excluyen de los predictores `label`, "
        f"`attack_cat` e `id`: este último está ordenado por clase y por sí solo alcanza un AUC de {_n(tr['auc_de_id_como_predictor'], 2)} "
        "en entrenamiento, así que usarlo sería una fuga. El diccionario de las 42 variables (grupo, tipo y descripción) está en el anexo G.")
    add("")
    add(f"**Auditoría.** No hay valores faltantes, infinitos ni negativos. El valor `-` de `service` ({_p(tr['service_guion'] / tr['filas'])} "
        "de las filas) es una categoría documentada («servicio poco usado»), no un faltante. `label` y `attack_cat` son consistentes en "
        f"todas las filas. `is_ftp_login` toma valores 2 y 4 aunque se describe como binaria; se reporta y no se corrige. "
        f"`state` tiene {len(bt['categorias_solo_en_test']['state'])} categorías que solo aparecen en prueba, por lo que la "
        "codificación debe tolerar categorías desconocidas.")
    add("")
    add("![Figura 1. Balance de clases y familias en la partición de entrenamiento. Los ataques son mayoría; Worms tiene 130 registros.](figures/eda_balance.png){w=100}")
    add(f"**Duplicados y fugas.** {tr['duplicados']['filas_con_predictores_repetidos']:,} filas de entrenamiento tienen predictores "
        f"idénticos a otra fila ({tr['duplicados']['grupos_unicos']:,} combinaciones únicas), y en "
        f"{tr['duplicados']['grupos_con_conflicto_de_label']} combinaciones conviven etiquetas distintas: esos registros son "
        "indistinguibles para cualquier modelo. Si un duplicado cae en entrenamiento y su copia en validación, la validación deja de "
        "medir generalización. Por eso todas las particiones internas se hacen por grupos de predictores idénticos. Además, "
        f"{bt['filas_test_con_predictores_en_train']:,} filas de prueba tienen **coincidencias de predictores** con el CSV de "
        "entrenamiento (42 valores idénticos). No es una fuga, porque ninguna decisión usó la prueba, pero esas filas miden en "
        "parte memoria; los CSV no permiten saber si son la misma conexión. La prueba oficial se evalúa intacta y se añade un "
        "análisis de sensibilidad (sección 6.5).")
    add("")
    add("**Análisis exploratorio** (solo con datos de entrenamiento). "
        f"{eda['variables_asimetria_gt_10']} de las {audit['esquema_predictores']['numericas']} variables numéricas tienen asimetría mayor "
        f"que 10 y, en la variable mediana, el {_p(eda['mediana_prop_fuera_iqr'])} de los valores cae fuera de 1.5 veces el rango "
        "intercuartílico. No se eliminaron: en tráfico de red un valor extremo puede ser precisamente el ataque. Para los modelos "
        "sensibles a la escala se aplica log(1+x), válida porque todas las variables son no negativas. Hay "
        f"{len(eda['pares_spearman_abs_ge_0.95'])} pares de variables con |ρ| de Spearman ≥ 0.95 (por ejemplo `tcprtt` con `synack` y "
        "`ackdat`): la información es redundante, lo que afecta a la interpretación de importancias. Las variables más asociadas con "
        "la etiqueta son " + ", ".join(f"`{k}` (ρ = {v})" for k, v in list(eda["top_asociadas_label"].items())[:4]) + ". La matriz de "
        "correlación, la asociación de cada variable con la etiqueta y la proporción de ceros están en las figuras E6 a E8 (anexo E).")
    add("")
    add("![Figura 2. Distribución de log(1+x) por clase para las 12 variables numéricas más asociadas con la etiqueta.](figures/eda_distribuciones.png){w=112}")

    # ------------------------------------------------------------------ 3. preprocesamiento
    add("## 3. Preprocesamiento y control de fugas")
    add("Todo el preprocesamiento vive dentro de un `Pipeline` de scikit-learn, de modo que medianas, medias, desviaciones y "
        "categorías se aprenden únicamente con las filas de entrenamiento de cada fold. Cada familia de modelos recibe el "
        "tratamiento que necesita, sobre los mismos datos y folds:")
    add("")
    add("- **Modelos sensibles a la escala** (regresión logística, SGD, SVM, k-NN, MLP, Naive Bayes): imputación por mediana, "
        "log(1+x), estandarización y one-hot de las categóricas.")
    add("- **Árboles y ensambles**: imputación y one-hot, sin escalar, porque sus particiones no dependen de la escala.")
    add("- **HistGradientBoosting**: categóricas nativas, sin one-hot.")
    add("")
    add(f"`proto` tiene {tr['cardinalidad_categoricas']['proto']} categorías, muchas con muy pocos registros; las que aparecen menos de "
        f"{cfg['onehot_min_frequency']} veces en el fold se agrupan como «infrecuente», y una categoría nunca vista se trata igual. "
        "No se usan códigos ordinales como si fueran distancias. La imputación no tiene efecto en estos datos (no hay faltantes), "
        "pero hace que el pipeline tolere archivos incompletos en la aplicación.")
    add("")
    add("Se controlaron tres vías de fuga: **por etiqueta** (se excluyen `label`, `attack_cat` e `id`), **por transformación** (nada se "
        "ajusta con datos de validación o prueba) y **por duplicados** (particiones por grupos). El remuestreo del experimento de "
        "desbalance se aplica dentro del pipeline, solo al entrenamiento de cada fold. Excepción menor: la parada temprana del MLP "
        "(sección 7).")
    add("")

    # ------------------------------------------------------------------ 4. modelos
    add("## 4. Modelos y fundamento")
    add("Sea x el vector de predictores ya transformado, y ∈ {0, 1} la etiqueta (1 = ataque) y s(x) el score continuo que produce "
        "cada modelo; se predice ataque cuando s(x) ≥ t, donde t es el umbral. Se compararon doce clasificadores de scikit-learn, "
        "un baseline y dos extensiones (XGBoost y LightGBM).")
    add("")
    add("**Modelos lineales.** La regresión logística modela la probabilidad de ataque con la función sigmoide y minimiza la "
        "pérdida logística con penalización L2; C controla cuánto se permite crecer a los pesos:")
    add("$$\\hat{p}(x)=\\sigma(w^{\\top}x+b)=\\frac{1}{1+e^{-(w^{\\top}x+b)}},\\qquad \\min_{w,b}\\ \\frac{1}{2}\\|w\\|^{2}+C\\sum_{i}\\log\\left(1+e^{-\\tilde{y}_{i}(w^{\\top}x_{i}+b)}\\right)$$")
    add("con ỹ ∈ {−1, +1}. SGD optimiza la misma pérdida por descenso de gradiente estocástico. La SVM lineal sustituye la pérdida "
        "logística por la bisagra al cuadrado, que solo penaliza los puntos dentro del margen o mal clasificados; su salida es una "
        "distancia con signo al hiperplano, no una probabilidad:")
    add("$$\\min_{w,b}\\ \\frac{1}{2}\\|w\\|^{2}+C\\sum_{i}\\max\\left(0,\\ 1-\\tilde{y}_{i}(w^{\\top}x_{i}+b)\\right)^{2}$$")
    add("**Árboles y ensambles.** Un árbol parte el espacio eligiendo en cada nodo la variable y el corte que más reducen la impureza "
        "de Gini, G = 1 − Σ pₖ², donde pₖ es la proporción de la clase k en el nodo. Random Forest promedia muchos árboles entrenados "
        "con muestras bootstrap y subconjuntos aleatorios de variables, lo que reduce la varianza; Extra Trees además elige los "
        "cortes al azar. El boosting construye el modelo de forma aditiva: cada árbol nuevo corrige los errores de los anteriores,")
    add("$$F_{m}(x)=F_{m-1}(x)+\\eta\\,h_{m}(x),\\qquad h_{m}\\approx-\\left.\\frac{\\partial\\,\\ell(y,F)}{\\partial F}\\right|_{F=F_{m-1}}$$")
    add("donde η es la tasa de aprendizaje y ℓ la pérdida logística. AdaBoost repondera los registros mal clasificados; Gradient "
        "Boosting ajusta cada árbol al gradiente de la pérdida; HistGradientBoosting hace lo mismo agrupando antes cada variable en "
        "un máximo de 255 intervalos, lo que lo vuelve mucho más rápido.")
    add("")
    add("**Otros.** k-NN estima la probabilidad como la fracción de ataques entre los k vecinos más cercanos (distancia de Minkowski "
        "de orden p). Naive Bayes gaussiano aplica la regla de Bayes suponiendo variables independientes y normales dentro de cada "
        "clase. El perceptrón multicapa compone capas h = ReLU(Wx + b) y minimiza la entropía cruzada con penalización α‖W‖².")
    add("")
    L += _table(["Modelo", "Hiperparámetros explorados", "Supuestos y sensibilidad"], [
        ["Regresión logística, SGD", "C o α, penalización, pesos de clase", "Frontera lineal; requiere escalar"],
        ["SVM lineal", "C, pesos de clase", "Frontera lineal; score sin calibrar"],
        ["k-NN", "k, ponderación, p", "Depende de la escala; inferencia costosa"],
        ["Árbol de decisión", "Profundidad, mínimo por hoja, pesos", "Alta varianza; no requiere escalar"],
        ["Random Forest, Extra Trees", "Árboles, profundidad, variables por corte, mínimo por hoja, pesos", "Baja varianza; modelos grandes"],
        ["Naive Bayes gaussiano", "Suavizado de varianza", "Independencia y normalidad condicionales"],
        ["AdaBoost", "Estimadores, tasa de aprendizaje, profundidad base", "Sensible a ruido en etiquetas"],
        ["Gradient Boosting, HistGB", "Iteraciones, tasa de aprendizaje, tamaño de árbol, regularización", "Riesgo de sobreajuste si η es alta"],
        ["MLP", "Capas, α, tasa de aprendizaje", "Requiere escalar; no convexo"],
    ], [1.5, 2.6, 2.1])

    # ------------------------------------------------------------------ 5. protocolo
    add("## 5. Protocolo experimental y métricas")
    if R is not None:
        add(f"1. **Particiones.** La partición de entrenamiento se dividió en desarrollo ({fz['n_desarrollo']:,} filas) y validación de "
            f"decisión ({fz['n_validacion']:,} filas), de forma estratificada por familia y agrupada por predictores idénticos. La "
            "partición de prueba se reservó.")
    else:
        add("1. **Particiones.** La partición de entrenamiento se divide en desarrollo (80 %) y validación de decisión (20 %), de forma "
            "estratificada por familia y agrupada por predictores idénticos. La partición de prueba se reserva.")
    add(f"2. **Búsqueda.** Para cada modelo se muestrearon configuraciones al azar y se validaron con los mismos "
        f"{cfg['profiles']['final']['folds']} folds de desarrollo. Antes, un benchmark exploratorio sobre una muestra fija de "
        f"{cfg['profiles']['benchmark']['sample_rows']:,} filas sirvió para medir costes (anexo B).")
    add("3. **Selección.** La mejor configuración de cada modelo se entrenó con todo el desarrollo. El campeón es el modelo del núcleo "
        f"con mayor AP en validación; si varios quedan a {cfg['tie_tolerance_ap']} o menos, se prefiere el más simple, luego el más "
        "rápido y luego el más pequeño.")
    add("4. **Umbral.** Para cada modelo se eligió en validación el umbral que maximiza el F1 de ataque (desempate: menor FPR). "
        "Es una regla académica fija, no el coste real de una organización.")
    add("5. **Congelación y prueba.** Pipelines, umbrales y reglas se guardaron con sus hashes y se evaluaron una sola vez en prueba. "
        "No se reentrenó después: el modelo evaluado es exactamente aquel para el que se eligió el umbral.")
    add("")
    add("**Métricas.** Con ataque como clase positiva: precisión = TP/(TP+FP), recall = TP/(TP+FN), FPR = FP/(FP+TN) y F1, su media "
        "armónica. F1 macro promedia el F1 de ambas clases por igual; F1 ponderado las pondera por su soporte. La accuracy sola "
        f"engaña: predecir siempre «ataque» acierta el {_p(tr['proporcion_ataque'])} en entrenamiento sin detectar nada útil. ROC-AUC "
        "mide la probabilidad de que un ataque reciba mayor score que un registro normal. La métrica de selección es **Average "
        "Precision (AP)**, AP = Σ (Rₙ − Rₙ₋₁) Pₙ, que resume la curva precisión-recall sin interpolar; se prefirió a ROC-AUC porque "
        "se concentra en la calidad de las alertas. Ambas dependen solo del orden de los scores, no del umbral. Las medias de "
        "validación cruzada se usaron para elegir hiperparámetros y por eso son optimistas; la desviación entre folds no es un "
        "intervalo de confianza.")
    add("")
    if R is None:
        add("## 6. Resultados")
        add("**Pendiente.** Ejecutar `tune`, `freeze`, `evaluate` y `report`.")
        return "\n".join(L) + "\n"
    L += _results_sections(cfg, R, audit)
    return "\n".join(L) + "\n"


def run_report(cfg: dict) -> None:
    R = _load_final()
    if R is not None:
        if R["preds"] is not None and R["val"] is not None:
            results_figures(R)
        else:
            missing = [f"res_{n}.png" for n in RESULT_FIGURES if not (FIG / f"res_{n}.png").exists()]
            if missing:
                raise FileNotFoundError(
                    f"Faltan results/predictions_test.csv.gz o predictions_val_final.csv.gz y también las figuras {missing}. "
                    "Restaura esos archivos desde el ZIP de la entrega o repite --stage evaluate.")
            log.warning("Sin results/predictions_*.csv.gz: se reutilizan las figuras res_*.png guardadas (no se redibujan).")
        if R["sens"] is None:
            log.warning("Falta results/sensibilidad_coincidencias.*: ejecuta --stage sensitivity y repite --stage report.")
    else:
        log.warning("Sin evaluación final: se genera un borrador sin resultados.")
    md = ROOT / "reports" / "reporte_tecnico.md"
    md.write_text(build_markdown(cfg, R), encoding="utf-8")
    cover = cfg.get("portada") or {}
    missing = [name for name, key, _ in _cover_rows(cover) if not cover.get(key)]
    if missing:
        log.warning("Portada sin completar (%s): escribe esos datos en el bloque `portada` de configs/default.yaml "
                    "y repite `--stage report`.", ", ".join(missing))
    info = markdown_to_pdf(md, md.with_suffix(".pdf"))
    log.info("Reporte: %s y .pdf (%d páginas: portada, %d de cuerpo con referencias y %d de anexos)",
             md.relative_to(ROOT), info["paginas"], info["cuerpo"], info["paginas"] - info["cuerpo"] - 1)
    if info["cuerpo"] > 10:
        log.warning("El cuerpo del reporte supera las 10 páginas sugeridas por la consigna.")


def _results_sections(cfg: dict, R: dict, audit: dict) -> list[str]:
    """Secciones 6 a 8, referencias y anexos. Todas las cifras salen de results/ y artifacts/final/."""
    fz, M, champ, order = R["frozen"], R["metrics"], R["champ"], R["order"]
    lab = {k: v["etiqueta"] for k, v in fz["modelos"].items()}
    info = fz["modelos"][champ]
    get = lambda model, split, kind="validacion": M[(M["modelo"] == model) & (M["split"] == split) & (M["umbral_tipo"] == kind)].iloc[0]
    search = pd.read_csv(RESULTS / "search_binary_final.csv")
    # Procedencia temporal: el experimento original son las filas anteriores a la congelación. Las posteriores
    # se excluyen por su fecha, sea cual sea su resultado, y se declaran en el anexo D.
    is_late = pd.to_datetime(search["timestamp"]) > pd.Timestamp(fz["congelado"])
    late, search = search[is_late], search[~is_late]
    status = json.loads((RESULTS / "search_binary_final_status.json").read_text(encoding="utf-8"))
    n_eval = search[search["status"] == "ok"].groupby("model").size()
    tr, te = audit["particiones"]["train"], audit["particiones"]["test"]
    star = lambda k: f"**{lab[k]}**" if k == champ else lab[k] + (" †" if k in ("xgb", "lgbm") else "")
    L: list[str] = []
    add = L.append

    # 6.1 validación cruzada
    add("## 6. Resultados")
    add("### 6.1 Validación cruzada en desarrollo")
    cv_best = search[search["status"] == "ok"].loc[lambda d: d.groupby("model")["mean_ap"].idxmax()].set_index("model")
    cv_order = cv_best.sort_values("mean_ap", ascending=False).index
    L += _table(["Modelo", "Config.", "AP (media ± desv.)", "ROC-AUC", "F1 macro", "Recall ataque", "Espec.", "Ajuste (s/fold)"],
                [[star(k), int(n_eval[k]), f"{_n(cv_best.loc[k, 'mean_ap'])} ± {_n(cv_best.loc[k, 'std_ap'])}", _n(cv_best.loc[k, "mean_roc_auc"]),
                  _n(cv_best.loc[k, "mean_f1_macro"]), _n(cv_best.loc[k, "mean_recall_ataque"]), _n(cv_best.loc[k, "mean_especificidad"]),
                  _n(cv_best.loc[k, "fit_s_mean"], 1)] for k in cv_order], [2.2, 0.8, 1.7, 1, 1, 1.1, 1.1, 1.1])
    real = [k for k in cv_order if k not in ("dummy", "gnb")]
    trunc = {k: v for k, v in status.items() if v.get("estado") != "completo"}
    add(f"Tabla 3. Mejor configuración de cada modelo: media y desviación entre los {int(cv_best['n_folds'].iloc[0])} folds de desarrollo "
        f"({int(cv_best['n_rows'].iloc[0]):,} filas), con el umbral estándar. «Config.» es el número de configuraciones evaluadas"
        + (" en el experimento original (anexo D). " if len(late) else ". ") +
        "† = extensión fuera de scikit-learn. " + ("Todas las búsquedas planificadas se completaron." if not trunc else
        "Búsquedas incompletas: " + "; ".join(f"{lab.get(k, k)} ({str(v.get('estado', v.get('motivo'))).replace('_', ' ')})" for k, v in trunc.items()) + "."))
    add("")
    add(f"Salvo Naive Bayes, todos los modelos quedan entre AP = {_n(cv_best.loc[real, 'mean_ap'].min())} y "
        f"{_n(cv_best.loc[real, 'mean_ap'].max())}: ordenar ataques por encima de tráfico normal es fácil en este dataset. Las "
        f"diferencias aparecen en el punto de operación: con el umbral estándar la especificidad va de "
        f"{_n(cv_best.loc[real, 'mean_especificidad'].min(), 3)} a {_n(cv_best.loc[real, 'mean_especificidad'].max(), 3)}. "
        f"Naive Bayes queda lejos (F1 macro {_n(cv_best.loc['gnb', 'mean_f1_macro'], 3)}) porque su supuesto de independencia no se "
        "sostiene con variables tan correlacionadas." if "gnb" in cv_best.index else "")
    add("")

    # 6.2 selección
    add("### 6.2 Selección del campeón en validación")
    tied = fz["empatados_en_validacion"]
    core_sorted = [k for k in order if k not in ("dummy", "xgb", "lgbm")]
    add(f"Entrenadas las mejores configuraciones con todo el desarrollo, el mayor AP en validación entre los modelos del núcleo es "
        f"{_n(fz['modelos'][core_sorted[0]]['val_ap'])} ({lab[core_sorted[0]]}). "
        + (f"Quedan en empate práctico (diferencia ≤ {cfg['tie_tolerance_ap']}) {len(tied)} modelos: "
           + ", ".join(f"{lab[k]} ({_n(fz['modelos'][k]['val_ap'])})" for k in tied)
           + f". Todos son del mismo nivel de complejidad, así que la regla predefinida elige el más rápido al predecir: **{info['etiqueta']}** "
             f"({info['predict_ms_por_1000']} ms por 1,000 registros, {info['size_mb']} MB)."
           if len(tied) > 1 else f"Ningún otro modelo queda a {cfg['tie_tolerance_ap']} o menos, así que el campeón es **{info['etiqueta']}**.")
        + f" Su umbral, elegido en validación, es {_n(info['umbral_validacion'], 3)} sobre la {info['tipo_score']} estimada.")
    add("")

    # 6.3 prueba
    add("### 6.3 Evaluación final en prueba")
    L += _table(["Modelo", "Umbral", "Acc.", "Prec.", "Recall", "F1 ataque", "F1 macro", "F1 pond.", "AUC", "AP", "FPR"],
                [[star(k), _n(get(k, "test")["umbral"], 3)] + [_n(get(k, "test")[c]) for c in
                 ("accuracy", "precision_ataque", "recall_ataque", "f1_ataque", "f1_macro", "f1_weighted", "roc_auc", "average_precision", "fpr")]
                 for k in order], [2.3, 0.9, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    ct, cd = get(champ, "test"), get("dummy", "test")
    best_test = max((k for k in order if k != "dummy"), key=lambda k: get(k, "test")["average_precision"])
    add(f"Tabla 4. Partición oficial de prueba (n = {int(ct['n']):,}; {_p(ct['prevalencia_ataque'])} de ataques), umbral elegido en "
        "validación para cada modelo. Acc. = accuracy; Prec. = precisión; AUC = ROC-AUC. Precisión y recall se refieren a la clase ataque. Orden: AP en validación. En negritas, el campeón.")
    add("")
    add(f"El campeón clasifica bien el {_p(ct['accuracy'])} de los registros de prueba, con F1 macro {_n(ct['f1_macro'])}. Detecta "
        f"{int(ct['tp']):,} de {int(ct['tp'] + ct['fn']):,} ataques y marca como ataque {int(ct['fp']):,} de {int(ct['fp'] + ct['tn']):,} "
        f"registros normales (FPR {_p(ct['fpr'])}). El baseline tiene accuracy {_n(cd['accuracy'])} y F1 macro {_n(cd['f1_macro'])}.")
    add("")
    if best_test != champ:
        bt = get(best_test, "test")
        add(f"La mejor cifra de AP observada en prueba es la de {lab[best_test]} ({_n(bt['average_precision'])} frente a "
            f"{_n(ct['average_precision'])} del campeón). El campeón no se cambia: elegir con la prueba convertiría esa cifra en una "
            "estimación optimista y dejaría al proyecto sin un conjunto independiente.")
        add("")
    boot = json.loads((RESULTS / "bootstrap_test.json").read_text(encoding="utf-8"))
    if boot:
        lo, hi = boot["diferencia_ic95"]
        add(f"Un bootstrap pareado de {boot['remuestras']} remuestras sobre las predicciones de prueba (sin reentrenar, suponiendo filas "
            f"independientes) da para la diferencia de AP entre {lab[boot['a']]} y {lab[boot['b']]} un intervalo del 95 % de "
            f"[{lo:+.4f}, {hi:+.4f}]. " + ("El intervalo incluye el cero: no hay evidencia de que uno supere al otro."
                                         if lo <= 0 <= hi else "El intervalo excluye el cero, pero la diferencia es de milésimas y el "
                                         "supuesto de independencia es dudoso con tantos registros repetidos; no se declara una superioridad práctica."))
        add("")
    add("![Figura 3. Comparación en prueba con el umbral de validación de cada modelo.](figures/res_comparacion.png){w=130}")
    add("![Figura 4. Curvas ROC (eje horizontal logarítmico) y precisión-recall en prueba. La línea discontinua marca la prevalencia.](figures/res_roc_pr.png){w=142}")
    add("![Figura 5. Matriz de confusión del campeón en prueba: conteos y proporciones por clase real.](figures/res_confusion.png){w=90}")

    # 6.4 umbral
    add("### 6.4 Efecto del umbral")
    rows = []
    for split, name in (("validacion", "Validación"), ("test", "Prueba")):
        for kind, kname in (("estandar", "Estándar"), ("validacion", "Elegido")):
            r = get(champ, split, kind)
            rows.append([name, f"{kname} ({_n(r['umbral'], 3)})", _n(r["recall_ataque"]), _n(r["precision_ataque"]), _n(r["fpr"]),
                         _n(r["f1_ataque"]), _n(r["f1_macro"]), int(r["fp"]), int(r["fn"])])
    L += _table(["Conjunto", "Umbral", "Recall", "Prec.", "FPR", "F1 ataque", "F1 macro", "FP", "FN"], rows, [1.2, 1.6, 1, 1, 1, 1, 1, 0.9, 0.9])
    cs = get(champ, "test", "estandar")
    add(f"Tabla 5. {info['etiqueta']} con el umbral estándar y con el elegido en validación. AP y ROC-AUC no cambian con el umbral.")
    add("")
    more_alerts = info["umbral_validacion"] < info["umbral_estandar"]
    add(f"El umbral elegido ({_n(info['umbral_validacion'], 3)}) es {'menor' if more_alerts else 'mayor'} que el estándar: "
        + (f"se alerta con menos evidencia. En prueba el recall pasa de {_p(cs['recall_ataque'])} a {_p(ct['recall_ataque'])} "
           f"({int(cs['fn'] - ct['fn']):,} ataques más detectados) y la FPR de {_p(cs['fpr'])} a {_p(ct['fpr'])} "
           f"({int(ct['fp'] - cs['fp']):,} falsas alarmas más)." if more_alerts else
           f"se exige más evidencia para alertar. En prueba la FPR pasa de {_p(cs['fpr'])} a {_p(ct['fpr'])} "
           f"({int(cs['fp'] - ct['fp']):,} falsas alarmas menos) y el recall de {_p(cs['recall_ataque'])} a {_p(ct['recall_ataque'])} "
           f"({int(ct['fn'] - cs['fn']):,} ataques menos detectados).")
        + (" Los dos umbrales casi coinciden, así que aquí la regla apenas cambia el resultado; la figura E2 (anexo E) muestra "
           "cuánto cambiaría con umbrales más alejados." if abs(info["umbral_validacion"] - info["umbral_estandar"]) < 0.02 else "")
        + " Cuál punto de operación conviene depende del coste relativo de cada error, que este proyecto no conoce.")
    add("")

    # 6.5 train / val / test y sensibilidad
    add("### 6.5 Entrenamiento, validación y prueba")
    top = [k for k in order if k != "dummy"][:4] + ["dummy"]
    if champ not in top:
        top.insert(0, champ)
    L += _table(["Modelo", "F1 macro: entren.", "valid.", "prueba", "prueba sin coincid.", "AP: entren.", "valid.", "prueba", "prueba sin coincid."],
                [[star(k)] + [_n(get(k, s)[c]) for c in ("f1_macro", "average_precision")
                              for s in ("ajuste_resustitucion", "validacion", "test", "test_sin_coincidencias")] for k in top],
                [2.2, 1.2, 1, 1, 1.3, 1.1, 1, 1, 1.3])
    cv_, cr = get(champ, "validacion"), get(champ, "ajuste_resustitucion")
    add("Tabla 6. Resustitución (el modelo evaluado sobre sus propios datos de ajuste), validación, prueba y prueba sin coincidencias "
        "exactas de predictores con el CSV de entrenamiento, con el umbral de validación. Los cuatro mejores en validación, el campeón y el baseline. Todas las métricas de entrenamiento y validación de los 15 modelos están en el anexo H.")
    add("")
    add(f"El campeón pasa de F1 macro {_n(cr['f1_macro'])} en resustitución a {_n(cv_['f1_macro'])} en validación y {_n(ct['f1_macro'])} "
        f"en prueba. La caída de validación a prueba no es solo sobreajuste: la mezcla de clases cambia ({_p(tr['proporcion_ataque'])} de "
        f"ataques en entrenamiento frente a {_p(te['proporcion_ataque'])} en prueba) y la FPR sube de {_p(cv_['fpr'])} a {_p(ct['fpr'])}, "
        "lo que indica que el tráfico normal de prueba se parece menos al de entrenamiento. El umbral, óptimo para la mezcla de "
        "validación, deja de serlo en prueba.")
    add("")
    L += _sensitivity_section(R, champ, info)

    # 6.6 desbalance y selección
    add("### 6.6 Desbalance y selección de variables")
    imb = pd.read_csv(RESULTS / "imbalance_final.csv")
    names = {"sin_correccion": "Sin corrección", "pesos_de_clase": "Pesos de clase", "random_oversampler": "RandomOverSampler"}
    L += _table(["Modelo", "Tratamiento", "AP (media ± desv.)", "F1 macro", "Recall ataque", "Espec.", "Ajuste (s/fold)"],
                [[lab[r["model"]], names[r["variante"]], f"{_n(r['mean_ap'])} ± {_n(r['std_ap'])}", _n(r["mean_f1_macro"]),
                  _n(r["mean_recall_ataque"]), _n(r["mean_especificidad"]), _n(r["fit_s_mean"], 1)] for _, r in imb.iterrows()],
                [1.8, 1.6, 1.6, 1, 1.1, 1.1, 1.1])
    add("Tabla 8. Tratamiento del desbalance en los dos mejores modelos de la validación cruzada (mismos folds, umbral estándar).")
    add("")
    spread = imb.groupby("model")["mean_ap"].agg(lambda s: s.max() - s.min()).max()
    g = imb.set_index(["model", "variante"])
    m0 = imb["model"].iloc[0]
    has_w = (m0, "pesos_de_clase") in g.index
    add(f"El tratamiento del desbalance casi no cambia la capacidad de ordenar (la mayor diferencia de AP entre variantes es "
        f"{'menor que 0.0001' if spread < 1e-4 else f'{spread:.4f}'}). Lo que cambia es el punto de operación con el umbral estándar: "
        + (f"en {lab[m0]}, los pesos de clase llevan la especificidad de {_n(g.loc[(m0, 'sin_correccion'), 'mean_especificidad'], 3)} a "
           f"{_n(g.loc[(m0, 'pesos_de_clase'), 'mean_especificidad'], 3)} y el recall de ataque de "
           f"{_n(g.loc[(m0, 'sin_correccion'), 'mean_recall_ataque'], 3)} a {_n(g.loc[(m0, 'pesos_de_clase'), 'mean_recall_ataque'], 3)}"
           if has_w else
           f"en {lab[m0]}, el sobremuestreo lleva la especificidad de {_n(g.loc[(m0, 'sin_correccion'), 'mean_especificidad'], 3)} a "
           f"{_n(g.loc[(m0, 'random_oversampler'), 'mean_especificidad'], 3)}")
        + ". Dar más peso a la clase minoritaria (aquí, la normal) equivale en la práctica a mover el umbral; no aporta información nueva. "
          "No se usó SMOTE: interpolar sobre variables one-hot produciría categorías fraccionarias sin sentido.")
    add("")
    sel = pd.read_csv(RESULTS / "selection_final.csv").set_index("variante")
    full, red = sel.loc["completo_42"], sel.loc["reducido_top20"]
    L += _table(["Variante", "AP (media ± desv.)", "F1 macro", "Ajuste completo (s)", "Predicción (ms por 1,000)", "Tamaño (MB)"],
                [[n, f"{_n(r['mean_ap'])} ± {_n(r['std_ap'])}", _n(r["mean_f1_macro"]), _n(r["fit_s_completo"], 1),
                  _n(r["predict_ms_por_1000"], 2), _n(r["size_mb"], 2)] for n, r in (("42 variables", full), ("20 variables", red))],
                [1.3, 1.6, 1, 1.4, 1.7, 1.1])
    add(f"Tabla 9. Ablación de selección de variables sobre {lab[full['model']]}. Las 20 variables se eligen dentro de cada fold con las "
        "importancias de un Extra Trees; el tamaño es el del pipeline sin comprimir.")
    add("")
    d_ap = red["mean_ap"] - full["mean_ap"]
    add(f"Con 20 variables el AP cambia {d_ap:+.4f} y el F1 macro {red['mean_f1_macro'] - full['mean_f1_macro']:+.4f}. "
        + ("Menos de la mitad de las variables conserva prácticamente todo el desempeño, coherente con la redundancia vista en la "
           "exploración. " if abs(d_ap) < 0.002 else "La reducción tiene un coste apreciable. ")
        + "Se mantiene el modelo completo como campeón porque así lo fijaba el protocolo y el ahorro no es necesario para la aplicación.")
    add("")

    # 6.7 importancia y familias
    add("### 6.7 Variables relevantes y familias difíciles")
    perm = R["perm"]
    add("La importancia por permutación mide cuánto cae el AP en validación al desordenar una variable. Las más influyentes para el "
        "campeón son " + ", ".join(f"`{r['variable']}` ({r['caida_ap_media']:.4f})" for _, r in perm.head(5).iterrows())
        + f". {int((perm['caida_ap_media'] < 0.0005).sum())} de las 42 variables producen una caída menor que 0.0005. Dos advertencias: "
          "cuando varias variables llevan la misma información (los pares correlacionados de la sección 2), permutar una sola apenas "
          "afecta porque las otras la suplen, así que su importancia aparece repartida; y la importancia describe lo que usa el "
          "modelo, no una relación causal con los ataques (figura E5, anexo E).")
    add("")
    fam = R["family"][R["family"]["modelo"] == champ].set_index("familia")
    atk = fam.drop(index="Normal").sort_values("tasa_deteccion")
    add("Por familia, el recall del campeón en prueba va de "
        + ", ".join(f"{_p(r['tasa_deteccion'])} en {f} (n = {int(r['soporte']):,})" for f, r in atk.head(3).iterrows())
        + f" hasta {_p(atk['tasa_deteccion'].iloc[-1])} en {atk.index[-1]}. El error dominante no está en los ataques sino en el tráfico "
          f"normal: la especificidad es {_p(fam.loc['Normal', 'tasa_deteccion'])} (figura E4, anexo E).")
    add("")

    # 6.8 multiclase
    mc_path = RESULTS / "metrics_multiclass.json"
    if mc_path.exists():
        mc = json.loads(mc_path.read_text(encoding="utf-8"))
        add("### 6.8 Extensión multiclase")
        mcf = fz["multiclase"]["modelos"]
        L += _table(["Modelo", "F1 macro CV", "F1 macro valid.", "F1 macro prueba", "F1 pond. prueba", "Acc. prueba", "AUC OvR macro"],
                    [[("**" + mcf[k]["etiqueta"] + "**") if k == mc["campeon"] else mcf[k]["etiqueta"], _n(mcf[k]["cv_f1_macro_media"]),
                      _n(mc["modelos"][k]["validacion"]["f1_macro"]), _n(mc["modelos"][k]["test"]["f1_macro"]),
                      _n(mc["modelos"][k]["test"]["f1_weighted"]), _n(mc["modelos"][k]["test"]["accuracy"]),
                      _n(mc["modelos"][k]["test"].get("roc_auc_ovr_macro"))] for k in mcf], [2, 1, 1.1, 1.1, 1.1, 1.1, 1.3])
        res = mc["modelos"][mc["campeon"]]["test"]
        worst = sorted(res["por_clase"].items(), key=lambda kv: kv[1]["f1"])[:3]
        add("Tabla 10. Clasificación directa de `attack_cat` (10 clases, Normal incluida), elegida por F1 macro en validación.")
        add("")
        add(f"Distinguir la familia es mucho más difícil que detectar el ataque: el mejor modelo llega a F1 macro "
            f"{_n(res['f1_macro'])} en prueba, frente a F1 ponderado {_n(res['f1_weighted'])}. La diferencia entre ambos la explican las "
            "familias pequeñas. Las peores son " + ", ".join(f"{k} (F1 {_n(v['f1'], 3)}, n = {v['soporte']:,})" for k, v in worst)
            + ". El detalle por clase y la matriz de confusión están en el anexo C.")
        add("")

    # 7. discusión
    add("## 7. Discusión y limitaciones")
    add("**Sobre la pregunta principal.** *Familia de clasificador:* los ensambles de árboles y el boosting ordenan algo mejor que los "
        "modelos lineales, pero la distancia es de milésimas de AP en validación y de alrededor de una centésima en prueba; casi cualquier modelo razonable separa bien estas clases. "
        "*Desbalance:* corregirlo desplaza el equilibrio entre recall y especificidad sin mejorar el ordenamiento. *Umbral:* es la "
        "decisión con mayor efecto práctico; cambia el número de falsas alarmas y de ataques perdidos mucho más que cambiar de modelo.")
    add("")
    add("**Validación frente a prueba.** El desempeño en prueba es menor que en validación para todos los modelos, sobre todo en "
        "especificidad. Las dos particiones oficiales no tienen la misma mezcla de clases ni, al parecer, el mismo tráfico normal, de "
        "modo que un umbral ajustado en una no se traslada bien a la otra. Es la limitación más importante para cualquier uso real: "
        "el umbral habría que recalibrarlo con datos del entorno donde se despliegue.")
    add("")
    add("**Limitaciones.**")
    add("- Los datos son de 2015 y los ataques, sintéticos. Nada aquí demuestra detección de ataques actuales o desconocidos.")
    add("- La prueba comparte con el entrenamiento combinaciones de predictores (sección 6.5) y un mismo proceso de generación: "
        "no equivale a datos de otra red. `sttl`, la variable más predictiva en este laboratorio, puede no serlo en otra.")
    add("- Siete variables `ct_*` cuentan conexiones en una ventana de 100 «according to the last time» (`ltime`, fin del "
        "flujo). No está documentado si la ventana es solo pasada ni si se calculó antes de separar las particiones: su "
        "disponibilidad al predecir y la independencia entre particiones quedan sin verificar (anexo F).")
    add("- La evaluación y la aplicación puntúan flujos ya terminados (duración, bytes y `state` solo se conocen al cerrarlos).")
    add("- Los scores no están calibrados (se llaman «probabilidad» solo por salir de `predict_proba`), y la regla de umbral "
        "maximiza F1 en validación: no representa el coste de ninguna organización.")
    add("- La búsqueda de hiperparámetros fue aleatoria y con presupuesto acotado, y el bootstrap supone filas independientes, "
        "lo que los registros repetidos no cumplen del todo.")
    sm = R["sens"][1]["mlp_parada_temprana"] if R["sens"] else None
    add("- La parada temprana del MLP valida sin agrupar duplicados"
        + (f" ({_p(sm['proporcion_media'])} de su validación interna tiene una coincidencia exacta)" if sm else "")
        + "; solo afecta al MLP, que no es el campeón (anexo F).")
    add("- Posteriores a la evaluación en prueba y sin efecto en campeón ni umbral: la variante «pesos de clase» de LightGBM "
        "(tabla 8) y la sensibilidad de la sección 6.5.")
    add("")
    add("## 8. Conclusiones y trabajo futuro")
    add(f"1. Con un protocolo común y sin fugas detectadas, {info['etiqueta']} alcanza en la prueba oficial AP {_n(ct['average_precision'])}, F1 "
        f"macro {_n(ct['f1_macro'])}, recall de ataque {_p(ct['recall_ataque'])} y FPR {_p(ct['fpr'])}.")
    add("2. La elección de modelo importa menos que la del umbral: los mejores modelos son prácticamente indistinguibles en AP.")
    add("3. El error que domina es la falsa alarma sobre tráfico normal, y crece al pasar de validación a prueba.")
    add("4. Identificar la familia del ataque es un problema distinto y bastante más difícil, sobre todo para las familias pequeñas.")
    add("5. Las coincidencias de predictores entre particiones inflan algo la prueba oficial; hay que medirlas y declararlas.")
    add("")
    add("Trabajo futuro: calibrar probabilidades y fijar el umbral con una matriz de costes; evaluar en otro dataset (por ejemplo "
        "CIC-IDS2017); probar SMOTENC; y una partición temporal con la versión completa, que conserva las marcas de tiempo.")
    add("")
    add("## Referencias")
    add("1. Moustafa, N., y Slay, J. (2015). UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 "
        "network data set). *Military Communications and Information Systems Conference (MilCIS)*, IEEE. doi:10.1109/MilCIS.2015.7348942")
    add("2. Moustafa, N., y Slay, J. (2016). The evaluation of Network Anomaly Detection Systems: Statistical analysis of the UNSW-NB15 "
        "data set and the comparison with the KDD99 data set. *Information Security Journal: A Global Perspective*, 25(1–3), 18–31. "
        "doi:10.1080/19393555.2015.1125974")
    add("3. UNSW Canberra. The UNSW-NB15 Dataset. https://research.unsw.edu.au/projects/unsw-nb15-dataset (consulta: 15/11/2026).")
    add("4. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.")
    add(f"5. scikit-learn {fz['versiones']['scikit-learn']}, guía de usuario: Common pitfalls and recommended practices; Metrics and scoring; "
        "Cross-validation. https://scikit-learn.org/stable/")
    add(f"6. Lemaître, G., Nogueira, F., y Aridas, C. (2017). Imbalanced-learn. *Journal of Machine Learning Research*, 18(17), 1–5. "
        f"Versión {fz['versiones']['imbalanced-learn']}: Common pitfalls. https://imbalanced-learn.org/stable/")
    add("")
    add("\\newpage")

    # anexos
    add("## Anexo A. Configuraciones congeladas")
    L += _table(["Modelo", "Hiperparámetros elegidos", "AP valid.", "Umbral", "Ajuste (s)", "ms por 1,000", "MB"],
                [[star(k), _params_text(fz["modelos"][k]["params"]), _n(fz["modelos"][k]["val_ap"]), _n(fz["modelos"][k]["umbral_validacion"], 3),
                  _n(fz["modelos"][k]["fit_s"], 1), _n(fz["modelos"][k]["predict_ms_por_1000"], 2), _n(fz["modelos"][k]["size_mb"], 2)]
                 for k in order], [1.8, 4.6, 0.9, 0.8, 0.9, 1, 0.7])
    warns = {lab[k]: v["avisos_ajuste"] for k, v in fz["modelos"].items() if v["avisos_ajuste"]}
    add(f"Tiempos medidos en {fz['versiones']['procesador']} ({fz['versiones']['plataforma']}), un proceso; predicción sobre un lote de "
        f"{info['lote_prediccion']:,} filas; tamaño del pipeline comprimido en disco. "
        + ("Avisos durante el ajuste final: " + "; ".join(f"{k}: {'; '.join(v)}" for k, v in warns.items()) + "."
           if warns else "Ningún ajuste final emitió avisos de convergencia."))
    add("")
    bench_path = RESULTS / "search_binary_benchmark.csv"
    if bench_path.exists():
        b = pd.read_csv(bench_path)
        b = b[b["status"] == "ok"]
        bb = b.loc[b.groupby("model")["mean_ap"].idxmax()].sort_values("mean_ap", ascending=False)
        from .models import REGISTRY
        add("## Anexo B. Benchmark exploratorio")
        L += _table(["Modelo", "AP (media ± desv.)", "ROC-AUC", "F1 macro", "Ajuste (s/fold)", "Puntuar (s/fold)"],
                    [[REGISTRY[r["model"]].label, f"{_n(r['mean_ap'])} ± {_n(r['std_ap'])}", _n(r["mean_roc_auc"]), _n(r["mean_f1_macro"]),
                      _n(r["fit_s_mean"], 1), _n(r["score_s_mean"], 1)] for _, r in bb.iterrows()], [2, 1.6, 1, 1, 1.2, 1.2])
        add(f"Muestra fija de {int(bb['n_rows'].iloc[0]):,} filas de desarrollo, {int(bb['n_folds'].iloc[0])} folds comunes, "
            f"{cfg['profiles']['benchmark']['n_configs']} configuraciones por modelo. Sirvió para medir costes y dimensionar la búsqueda "
            "final. No es comparable con la tabla 3 (tamaños de entrenamiento distintos). SVC con kernel RBF solo se evaluó aquí: su "
            "coste crece de forma cuadrática con el número de filas.")
        add("")
    if mc_path.exists():
        add("## Anexo C. Multiclase: detalle por familia")
        L += _table(["Familia", "Precisión", "Recall", "F1", "Soporte"],
                    [[k, _n(v["precision"], 3), _n(v["recall"], 3), _n(v["f1"], 3), f"{v['soporte']:,}"] for k, v in res["por_clase"].items()],
                    [2, 1, 1, 1, 1])
        add(f"{fz['multiclase']['modelos'][mc['campeon']]['etiqueta']} en prueba. Ninguna clase se omite.")
        add("")
        add("![Figura C1. Matriz de confusión multiclase en prueba, normalizada por clase real.](figures/res_multiclase.png){w=140}")
    add("## Anexo D. Reproducibilidad")
    add(f"Semilla {fz['semilla']}. Python {fz['versiones']['python']}, scikit-learn {fz['versiones']['scikit-learn']}, NumPy "
        f"{fz['versiones']['numpy']}, pandas {fz['versiones']['pandas']}, imbalanced-learn {fz['versiones']['imbalanced-learn']}. Protocolo "
        f"congelado el {fz['congelado']}. Una semilla fija no garantiza resultados idénticos bit a bit en otra plataforma o versión.")
    add("")
    add("Orden de ejecución de `python proyecto_final.py --stage <etapa>`: audit, eda, benchmark, tune, freeze, evaluate, "
        "sensitivity, report. "
        "Los índices de las particiones están en `artifacts/splits.npz`; las predicciones por registro, en "
        "`results/predictions_test.csv.gz`; el registro de evaluaciones sobre prueba, en `results/evaluation_log.json`. "
        "Para una revisión en segundos sin reentrenar: `--stage demo` (campeón congelado sobre registros de demo) y "
        "`--stage quick` (tres modelos sobre una muestra de entrenamiento); ver README.")
    add("")
    if len(late):
        add("**Ejecuciones posteriores al experimento original.** `results/search_binary_final.csv` contiene "
            f"{len(search) + len(late)} filas: {len(search)} del experimento original y {len(late)} añadida(s) después de la "
            f"congelación ({fz['congelado']}), al relanzarse la búsqueda por accidente: "
            + "; ".join(f"{lab.get(r['model'], r['model'])} ({_params_text(json.loads(r['params']))}), {r['timestamp']}"
                        for _, r in late.iterrows())
            + ". Se conservan en el archivo, pero quedan fuera de todas las tablas y recuentos de este reporte por su fecha "
              "de ejecución, no por su resultado: no formaron parte de la búsqueda de la que salió lo congelado.")
        add("")
    add("## Anexo E. Figuras complementarias")
    add("![Figura E1. Categorías más frecuentes y proporción de ataque en cada una (entrenamiento).](figures/eda_categoricas.png){w=140}")
    add("![Figura E2. Recall, precisión, F1 y FPR del campeón en validación según el umbral.](figures/res_umbral.png){w=115}")
    add("![Figura E3. F1 macro y AP en resustitución, validación y prueba.](figures/res_train_val_test.png){w=150}")
    add("![Figura E4. Recall del campeón por familia de ataque en prueba; para Normal se muestra la especificidad.](figures/res_familias.png){w=115}")
    add("![Figura E5. Importancia por permutación en validación (15 variables principales; barras de error: desviación entre repeticiones).](figures/res_importancia.png){w=95}")
    add("![Figura E6. Correlación de Spearman entre las 39 variables numéricas (desarrollo). Los bloques rojos son grupos de variables redundantes.](figures/eda_correlacion.png){w=135}")
    add("![Figura E7. Correlación de Spearman de cada variable numérica con la etiqueta (desarrollo); no implica causalidad.](figures/eda_objetivo.png){w=160}")
    add("![Figura E8. Valores faltantes (ninguno) y proporción de ceros por variable numérica (desarrollo).](figures/eda_faltantes_ceros.png){w=160}")
    if R["sens"]:
        L += _sensitivity_annex(R, champ, info, order, star)
    L += _dictionary_annex()
    L += _train_metrics_annex(order, get, star)
    return L


SENS_NAMES = {"test_oficial": "Prueba oficial", "sin_exactas": "**Sin coincidencias exactas**",
              "sin_exactas_ni_aproximadas": "Sin exactas ni aproximadas (exploratorio)", "solo_exactas": "Solo exactas",
              "solo_aproximadas": "Solo aproximadas (sin las exactas)"}


def _sens_table(c: pd.DataFrame, cuts) -> list[str]:
    return _table(["Corte de prueba", "Filas", "Ataques", "Normales", "% ataque", "AP", "F1 macro", "Recall ataque", "FPR"],
                  [[SENS_NAMES[k], f"{int(c.loc[k, 'n']):,}", f"{int(c.loc[k, 'ataques']):,}", f"{int(c.loc[k, 'normales']):,}",
                    _p(c.loc[k, "prevalencia_ataque"]), _n(c.loc[k, "average_precision"]), _n(c.loc[k, "f1_macro"]),
                    _n(c.loc[k, "recall_ataque"]), _n(c.loc[k, "fpr"])] for k in cuts],
                  [2.7, 0.9, 0.9, 0.9, 0.9, 0.8, 0.9, 1, 0.8])


def _sensitivity_section(R: dict, champ: str, info: dict) -> list[str]:
    """Tabla 7 (cuerpo): el campeón en los cortes de prueba guardados por --stage sensitivity."""
    if R["sens"] is None:
        return ["**Sensibilidad a coincidencias: pendiente.** Ejecuta `python proyecto_final.py --stage sensitivity` y repite "
                "`--stage report`.", ""]
    sd, meta = R["sens"]
    c, co = sd[sd["modelo"] == champ].set_index("corte"), meta["coincidencias"]
    dm = sd[sd["modelo"] == "dummy"].set_index("corte")
    o, a = c.loc["test_oficial"], c.loc["sin_exactas_ni_aproximadas"]
    L = [f"**Sensibilidad a coincidencias de predictores.** {co['exactas']:,} filas de prueba coinciden exactamente en los 42 "
         f"predictores con alguna fila del CSV de entrenamiento ({co['exactas_con_desarrollo']:,} con desarrollo, con el que se "
         f"ajustó el campeón; {co['exactas_solo_con_validacion']:,} solo con validación). Como sensibilidad exploratoria se quitan "
         "además las coincidencias aproximadas (criterio en el anexo F).", ""]
    L += _sens_table(c, ("test_oficial", "sin_exactas", "sin_exactas_ni_aproximadas"))
    L += [f"Tabla 7. {info['etiqueta']}, umbral congelado de validación ({_n(info['umbral_validacion'], 3)}), predicciones de la "
          "evaluación única. Cortes complementarios y todos los modelos, en el anexo F.", "",
          "La prueba oficial es la cifra comparable con el benchmark; la referencia prudente, la prueba sin coincidencias exactas. "
          "La caída al quitar también las aproximadas no es solo memoria: más del 80 % de las filas con coincidencia son "
          "ataques, así que cambian la prevalencia "
          f"({_p(o['prevalencia_ataque'])} → {_p(a['prevalencia_ataque'])}) y la composición de los ejemplos. Hasta el baseline, que "
          f"no aprende nada, pasa de F1 macro {_n(dm.loc['test_oficial', 'f1_macro'])} a "
          f"{_n(dm.loc['sin_exactas_ni_aproximadas', 'f1_macro'])}. La FPR casi no cambia: las falsas alarmas no vienen de las "
          "coincidencias.", ""]
    return L


def _sensitivity_annex(R: dict, champ: str, info: dict, order: list[str], star) -> list[str]:
    """Anexo F: criterio, cortes complementarios del campeón, todos los modelos y límites del control de fugas."""
    sd, meta = R["sens"]
    c, co, sm = sd[sd["modelo"] == champ].set_index("corte"), meta["coincidencias"], meta["mlp_parada_temprana"]
    crit = meta["criterio_aproximado"]
    L = ["## Anexo F. Coincidencias de predictores y límites del control de fugas",
         f"**Criterios.** *Exacta:* los 42 predictores idénticos, valor a valor, a los de alguna fila del CSV oficial de "
         f"entrenamiento (desarrollo + validación); no intervienen `id`, `label` ni `attack_cat`. Hay {co['exactas']:,} filas y "
         f"{co['combinaciones_exactas_distintas']:,} combinaciones distintas. Los CSV no incluyen IP, puertos ni marcas de tiempo: "
         "no permiten saber si una coincidencia es la misma conexión repetida o dos conexiones distintas con los mismos valores. "
         f"*Aproximada (exploratoria):* las {len(crit['redondeadas_a_1_cifra_significativa'])} variables numéricas se redondean a una "
         "cifra significativa (redondeo a la mitad par; el 0 se conserva) y "
         + ", ".join(f"`{x}`" for x in crit["comparadas_exactamente"]) + " se comparan exactamente. Puede agrupar flujos "
         "distintos: `sttl` 252 y 254 se vuelven 300, y conteos `ct_*` de 15 a 25 se vuelven 20. Toda coincidencia exacta es "
         f"también aproximada; {co['solo_aproximadas']:,} filas lo son sin ser exactas. El criterio se fijó en la auditoría de "
         "fugas antes de calcularlo; allí se unió con un nivel de dos cifras, que aquí se omite (cambia 5 de 82,332 filas).", ""]
    L += _sens_table(c, list(SENS_NAMES))
    L += [f"Tabla F1. {info['etiqueta']} en todos los cortes. Oficial = solo exactas + solo aproximadas + sin exactas ni "
          "aproximadas; los conteos se verifican al generar `results/sensibilidad_coincidencias.csv`.", ""]
    cuts = ("test_oficial", "sin_exactas", "sin_exactas_ni_aproximadas")
    s2 = sd.set_index(["modelo", "corte"])
    L += _table(["Modelo", "F1 macro: oficial", "sin exactas", "sin exactas ni aprox.", "AP: oficial", "sin exactas",
                 "sin exactas ni aprox."],
                [[star(k)] + [_n(s2.loc[(k, cut), col]) for col in ("f1_macro", "average_precision") for cut in cuts] for k in order],
                [2.2, 1.2, 1.1, 1.5, 1.1, 1.1, 1.5])
    L += ["Tabla F2. Todos los modelos, umbral congelado de validación de cada uno.", "",
          "**Variables `ct_*`.** El diccionario oficial define `ct_srv_src`, `ct_srv_dst`, `ct_dst_ltm`, `ct_src_ltm`, "
          "`ct_src_dport_ltm`, `ct_dst_sport_ltm` y `ct_dst_src_ltm` como el número de conexiones con la misma dirección de "
          "origen o destino, servicio o puerto «in 100 connections according to the last time (26)»; la variable 26 es `ltime`, "
          "la marca de fin del flujo. No está documentado si esas 100 conexiones son solo anteriores a la actual, ni si los "
          "conteos se calcularon sobre la captura completa antes de separar entrenamiento y prueba. Las particiones no traen IP "
          "ni tiempos, así que no se pueden recalcular: quedan sin verificar su disponibilidad en el momento de predecir y la "
          "independencia entre particiones a través de ellas.", "",
          f"**Parada temprana del MLP.** `MLPClassifier(early_stopping=True)` aparta un {_p(sm['validation_fraction'], 0)} de su "
          "entrenamiento, estratificado por la etiqueta y sin agrupar duplicados, para decidir cuándo parar. Simulando esa "
          f"partición sobre desarrollo con cinco semillas, el {_p(sm['proporcion_media'])} de esa validación interna tiene una "
          "coincidencia exacta de predictores en el entrenamiento interno. Solo afecta al criterio de parada del MLP, que no es "
          "el campeón; no alcanza a los folds externos, a la validación de decisión ni a la prueba.", ""]
    return L
