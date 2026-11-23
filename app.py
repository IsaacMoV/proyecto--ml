"""Sentinel — panel de demostración (Streamlit).

Ejecuta inferencia real con el pipeline congelado sobre registros del dataset. Nunca entrena:
solo lee artefactos y tablas ya guardados. No necesita data/raw.

    python -m streamlit run app.py
"""
from __future__ import annotations

import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.data import CATEGORICAL, FAMILY, LABEL, NUMERIC, PREDICTORS, ROOT
from src.evaluation import binary_metrics, predict_at
from src.inference import (RESTORE_HINT, SchemaError, find_frozen, load_champion, predict_frame, read_user_csv,
                           validate_frame)
from src.models import continuous_scores

RESULTS = ROOT / "results"
TEAL, AMBER, RED, GREY = "#2dd4bf", "#f59e0b", "#ef4444", "#94a3b8"
SCENARIOS = {"representativo": "Representativo (muestra aleatoria)", "rafaga_dos": "Pedagógico: ráfaga DoS",
             "reconocimiento": "Pedagógico: reconocimiento", "familias_dificiles": "Pedagógico: familias difíciles"}
SPLITS = {"test": "Test oficial", "validacion": "Validación de decisión",
          "ajuste_resustitucion": "Entrenamiento (resustitución)",
          "test_sin_coincidencias": "Test sin coincidencias exactas de predictores con train (sensibilidad)"}
METRIC_COLS = {"accuracy": "Accuracy", "precision_ataque": "Precisión (ataque)", "recall_ataque": "Recall (ataque)",
               "f1_ataque": "F1 (ataque)", "f1_macro": "F1 macro", "f1_weighted": "F1 ponderado",
               "roc_auc": "ROC-AUC", "average_precision": "AP", "fpr": "FPR"}

st.set_page_config(page_title="Sentinel · detección de intrusiones", page_icon="🛡️", layout="wide")


# ----------------------------------------------------------------------------- recursos en caché

@st.cache_resource(show_spinner="Cargando el pipeline congelado…")
def get_model():
    frozen = find_frozen()
    if frozen is None:
        return None, None, f"Falta artifacts/final/frozen.json. {RESTORE_HINT}"
    try:
        return frozen, load_champion(frozen), ""
    except Exception as exc:  # artefacto ausente o alterado: se explica, no se simula
        return frozen, None, str(exc)


@st.cache_data
def read_table(name: str) -> pd.DataFrame | None:
    path = RESULTS / name
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def read_json(rel: str):
    path = ROOT / rel
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_data
def get_demo() -> pd.DataFrame | None:
    path = ROOT / "data" / "demo" / "demo_records.csv"
    return pd.read_csv(path) if path.exists() else None


# Sin artefactos no se simula nada. El modelo ya está entrenado: lo primero es restaurar sus archivos.
MODEL_MISSING = "**Modelo no disponible: faltan artefactos o no pasan la verificación.** "
DEMO_MISSING = ("Faltan los datos de demo (`data/demo/demo_records.csv` y `.json`). Restáuralos desde el ZIP de la "
                "entrega o tu respaldo; solo si no existe copia se regeneran con `--stage evaluate`.")


def require_model():
    frozen, pipe, err = get_model()
    if pipe is None:
        st.warning(MODEL_MISSING + err)
        st.stop()
    if not frozen["es_resultado_final"]:
        st.warning(f"⚠️ Modelo de prueba (perfil «{frozen['perfil']}», {frozen['n_desarrollo']:,} filas). "
                   "Sirve para verificar la app; **no** es el resultado final.")
    return frozen, pipe


def champion_info(frozen: dict) -> dict:
    return frozen["modelos"][frozen["campeon"]]


def fmt(x, pct=False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "N/A"
    return f"{x:.1%}" if pct else f"{x:.4f}"


# ----------------------------------------------------------------------------- 1. Resumen

def page_resumen():
    st.title("🛡️ Sentinel")
    st.subheader("Detección de intrusiones con UNSW-NB15 mediante clasificación supervisada")
    st.markdown(
        "**Pregunta.** ¿Cómo influyen la familia de clasificador, el tratamiento del desbalance y el umbral de "
        "decisión en la detección de ataques y en la tasa de falsas alarmas?\n\n"
        "Cada registro resume un flujo de red con 42 variables (duración, bytes, paquetes, TTL, protocolo, "
        "servicio…). El modelo estima si el flujo es **normal** o **ataque**.")
    frozen, pipe, err = get_model()
    audit = read_json("results/audit.json")
    c = st.columns(4)
    if audit:
        tr, te = audit["particiones"]["train"], audit["particiones"]["test"]
        c[0].metric("Registros de entrenamiento", f"{tr['filas']:,}", f"{tr['proporcion_ataque']:.1%} ataque", delta_color="off")
        c[1].metric("Registros de test", f"{te['filas']:,}", f"{te['proporcion_ataque']:.1%} ataque", delta_color="off")
    c[2].metric("Predictores", len(PREDICTORS), "39 numéricos · 3 categóricos", delta_color="off")
    c[3].metric("Estado del modelo", "✅ Cargado" if pipe is not None else "⚠️ No disponible")

    st.divider()
    if pipe is None:
        st.warning(MODEL_MISSING + err)
    else:
        info = champion_info(frozen)
        st.markdown(f"### Modelo activo: {info['etiqueta']}")
        if not frozen["es_resultado_final"]:
            st.warning(f"⚠️ Modelo de prueba (perfil «{frozen['perfil']}»): no es el resultado final.")
        metrics = read_table("metrics_final.csv") if frozen["es_resultado_final"] else None
        c = st.columns(5)
        c[0].metric("Umbral oficial", f"{info['umbral_validacion']:.3f}", f"sobre {info['tipo_score']}", delta_color="off")
        c[1].metric("AP en validación", fmt(info["val_ap"]))
        if metrics is not None:
            row = metrics.query("modelo == @frozen['campeon'] and split == 'test' and umbral_tipo == 'validacion'").iloc[0]
            c[2].metric("Recall de ataque (test)", fmt(row["recall_ataque"], True))
            c[3].metric("Falsas alarmas, FPR (test)", fmt(row["fpr"], True))
            c[4].metric("F1 macro (test)", fmt(row["f1_macro"]))
        else:
            c[2].info("Falta `results/metrics_final.csv`: restáuralo desde el ZIP de la entrega o tu respaldo.")
        st.caption(f"Entrenado con {frozen['n_desarrollo']:,} registros de desarrollo; umbral elegido en "
                   f"{frozen['n_validacion']:,} de validación. Congelado el {frozen['congelado'][:10]}. "
                   f"Tamaño {info['size_mb']} MB · {info['predict_ms_por_1000']} ms por 1,000 registros "
                   f"(lote de {info['lote_prediccion']:,}).")

    st.markdown("### Límites de esta demostración")
    st.markdown(
        "- Es un **benchmark de laboratorio publicado en 2015**: no demuestra protección de redes actuales ni "
        "detección de ataques desconocidos.\n"
        "- El monitor **reproduce registros del dataset** y puntúa **flujos ya terminados**; no captura tráfico de "
        "esta red, no detecta durante la conexión ni bloquea nada.\n"
        "- Las importancias de variables describen al modelo; **no prueban causalidad**.\n"
        "- El umbral se eligió maximizando F1 en validación; no representa el coste real de una organización.")


# ----------------------------------------------------------------------------- 2. Monitor

def page_monitor():
    st.title("📡 Monitor")
    st.info("**Reproducción de registros del dataset; inferencia en vivo.** Cada registro que aparece se "
            "clasifica en ese momento con el pipeline congelado. Cada registro es un **flujo ya terminado** (duración, "
            "bytes y estado se conocen al cerrarse): no es detección durante la conexión ni tráfico de esta red.", icon="ℹ️")
    frozen, pipe = require_model()
    demo, meta = get_demo(), read_json("data/demo/demo_records.json")
    if demo is None:
        st.warning(DEMO_MISSING)
        st.stop()
    info = champion_info(frozen)

    c = st.columns([3, 2, 3])
    scenario = c[0].selectbox("Escenario", list(SCENARIOS), format_func=SCENARIOS.get)
    speed = c[1].select_slider("Registros por segundo", [1, 2, 5, 10, 25, 50], value=5)
    lo, hi = (0.0, 1.0) if info["tipo_score"] == "probabilidad" else info["rango_score_validacion"]
    thr = c[2].slider(f"Umbral de alerta (sobre {info['tipo_score']} del modelo)", float(lo), float(hi),
                      float(np.clip(info["umbral_validacion"], lo, hi)), key="mon_thr")
    st.caption(f"{meta['escenarios'][scenario]} · Umbral oficial registrado: **{info['umbral_validacion']:.3f}**. "
               "Moverlo aquí es exploratorio y no altera los resultados finales.")

    mon = st.session_state.setdefault("mon", {"scenario": scenario, "pos": 0, "playing": False, "scores": []})
    if mon["scenario"] != scenario:
        mon.update(scenario=scenario, pos=0, playing=False, scores=[])
    rows = demo[demo["escenario"] == scenario].reset_index(drop=True)

    b = st.columns([1, 1, 1, 4])
    if b[0].button("▶ Iniciar", disabled=mon["playing"] or mon["pos"] >= len(rows), use_container_width=True):
        mon["playing"] = True
    if b[1].button("⏸ Pausar", disabled=not mon["playing"], use_container_width=True):
        mon["playing"] = False
    if b[2].button("↺ Reiniciar", use_container_width=True):
        mon.update(pos=0, playing=False, scores=[])
    reveal = b[3].toggle("Revelar la etiqueta real después de predecir", key="mon_reveal")

    @st.fragment(run_every=1.0 if mon["playing"] else None)
    def live():
        if mon["playing"]:
            new = rows.iloc[mon["pos"]: mon["pos"] + speed]
            if len(new):
                X, _, _, _ = validate_frame(new, frozen)          # separa X; las etiquetas no llegan al modelo
                mon["scores"].extend(continuous_scores(pipe, X)[0].tolist())
                mon["pos"] += len(new)
            if mon["pos"] >= len(rows):
                mon["playing"] = False
                st.rerun()
        seen = rows.iloc[: mon["pos"]].copy()
        seen["score"] = mon["scores"]
        seen["alerta"] = predict_at(seen["score"], thr) == 1
        st.progress(mon["pos"] / len(rows), text=f"{mon['pos']:,} de {len(rows):,} registros reproducidos")
        k = st.columns(5)
        k[0].metric("Registros procesados", f"{len(seen):,}")
        k[1].metric("⚠️ Alertas emitidas", f"{int(seen['alerta'].sum()):,}")
        k[2].metric("Tasa de alertas", fmt(seen["alerta"].mean(), True) if len(seen) else "—")
        if reveal and len(seen):
            m = binary_metrics(seen[LABEL], seen["score"], thr)
            k[3].metric("Recall de ataque (demo)", fmt(m["recall_ataque"], True), f"{m['fn']} no detectados", delta_color="off")
            k[4].metric("Falsas alarmas, FPR (demo)", fmt(m["fpr"], True), f"{m['fp']} falsas", delta_color="off")
        if not len(seen):
            st.caption("Pulsa **Iniciar** para comenzar la reproducción.")
            return
        left, right = st.columns([2, 3])
        with left:
            acc = pd.DataFrame({"registro": np.arange(1, len(seen) + 1), "Alertas del modelo": seen["alerta"].cumsum().to_numpy()})
            if reveal:
                acc["Ataques reales"] = seen[LABEL].cumsum().to_numpy()
            acc = acc.melt("registro", var_name="serie", value_name="acumulado")
            st.altair_chart(
                alt.Chart(acc).mark_line(strokeWidth=2.5).encode(
                    x=alt.X("registro:Q", title="registros reproducidos"), y=alt.Y("acumulado:Q", title="acumulado"),
                    color=alt.Color("serie:N", title=None, legend=alt.Legend(orient="top"),
                                    scale=alt.Scale(domain=["Alertas del modelo", "Ataques reales"], range=[AMBER, GREY])),
                    strokeDash=alt.StrokeDash("serie:N", legend=None)).properties(height=300),
                use_container_width=True)
        with right:
            last = seen.tail(12).iloc[::-1]
            view = pd.DataFrame({
                "ID de demo": "D-" + last["orden"].astype(str).str.zfill(4),
                "proto": last["proto"], "service": last["service"], "state": last["state"],
                "sbytes": last["sbytes"], "dur (s)": last["dur"].round(4), "score": last["score"],
                "Predicción": np.where(last["alerta"], "🔺 ALERTA", "🟦 Normal"),
            })
            if reveal:
                real = last[LABEL] == 1
                view["Real"] = np.where(real, "ataque · " + last[FAMILY], "normal")
                view["Resultado"] = np.select(
                    [real & last["alerta"], ~real & ~last["alerta"], ~real & last["alerta"]],
                    ["✔ detectado", "✔ correcto", "✖ falsa alarma"], "✖ no detectado")
            st.dataframe(view, hide_index=True, use_container_width=True, height=300, column_config={
                "score": st.column_config.ProgressColumn(info["tipo_score"], min_value=float(lo), max_value=float(hi), format="%.3f")})
        st.caption("«ID de demo» es un identificador visual; el dataset no incluye IP ni dispositivos. "
                   + ("Las métricas de esta demo no sustituyen a las del test completo (ver «Comparar modelos»)."
                      if reveal else "Activa «Revelar la etiqueta real» para comparar con la verdad."))

    live()


# ----------------------------------------------------------------------------- 3. Analizar CSV

def page_csv():
    st.title("📄 Analizar CSV")
    frozen, pipe = require_model()
    info = champion_info(frozen)
    cfg_app = frozen["config"]["app"]
    st.markdown(
        f"Sube un CSV con las **mismas 42 columnas y unidades** que las particiones de UNSW-NB15 (el orden no "
        f"importa). Límites: **{cfg_app['max_upload_mb']} MB** y **{cfg_app['max_rows']:,} filas**. El archivo se "
        "procesa en memoria y no se guarda. Si incluye `label`, se separa antes de predecir y solo se usa para evaluar.")
    with st.expander("Columnas requeridas"):
        st.write("**Numéricas:** " + ", ".join(f"`{c}`" for c in NUMERIC))
        st.write("**Categóricas:** " + ", ".join(f"`{c}`" for c in CATEGORICAL))
    demo = get_demo()
    if demo is not None:
        sample = demo[demo["escenario"] == "representativo"].head(300)
        st.download_button("⬇ Descargar un CSV de ejemplo (300 registros de demo, con etiquetas)",
                           sample.drop(columns=["orden", "escenario", "id_test"]).to_csv(index=False), "ejemplo_sentinel.csv", "text/csv")
    up = st.file_uploader("Archivo CSV", type=["csv"])
    if up is None:
        return
    if up.size > cfg_app["max_upload_mb"] * 1e6:
        st.error(f"El archivo pesa {up.size / 1e6:.1f} MB; el límite es {cfg_app['max_upload_mb']} MB.")
        return
    try:
        df = read_user_csv(up.getvalue(), cfg_app["max_rows"])
        X, y, fam, notes = validate_frame(df, frozen)
    except SchemaError as exc:
        st.error(f"**Archivo no compatible.** {exc}")
        return
    for note in notes:
        st.warning(note)
    out = predict_frame(pipe, X, info["umbral_validacion"])
    n_alert = int(out["prediccion"].sum())
    c = st.columns(4)
    c[0].metric("Filas analizadas", f"{len(out):,}")
    c[1].metric("⚠️ Alertas", f"{n_alert:,}", fmt(n_alert / len(out), True), delta_color="off")
    c[2].metric("Umbral oficial", f"{info['umbral_validacion']:.3f}", info["tipo_score"], delta_color="off")
    if y is not None:
        m = binary_metrics(y, out["score"], info["umbral_validacion"])
        st.markdown("#### Evaluación opcional con las etiquetas del archivo")
        e = st.columns(5)
        for col, key, pct in zip(e, ["recall_ataque", "precision_ataque", "fpr", "f1_macro", "average_precision"], [1, 1, 1, 0, 0]):
            col.metric(METRIC_COLS[key], fmt(m[key], bool(pct)))
        st.caption(f"TP {m['tp']} · FP {m['fp']} · FN {m['fn']} · TN {m['tn']}. Válido solo para este archivo.")
    else:
        c[3].info("Sin `label` válido: no se calculan métricas.")
    result = pd.concat([df.reset_index(drop=True), out.reset_index(drop=True)], axis=1)
    st.dataframe(result[["score", "clase_predicha"] + PREDICTORS].head(500), hide_index=True, use_container_width=True)
    st.download_button("⬇ Descargar resultados (CSV)", result.to_csv(index=False), "predicciones_sentinel.csv", "text/csv")


# ----------------------------------------------------------------------------- 4. Comparar modelos

def page_comparar():
    st.title("📊 Comparar modelos")
    st.caption("Resultados precalculados y guardados. Esta página nunca entrena ni carga los demás modelos.")
    frozen = find_frozen()
    metrics = read_table("metrics_final.csv")
    tab_final, tab_bench, tab_abl, tab_mc = st.tabs(
        ["Evaluación final", "Benchmark exploratorio", "Desbalance y selección", "Multiclase por familia"])

    with tab_final:
        if metrics is None or frozen is None:
            st.warning("Faltan `results/metrics_final.csv` o `artifacts/final/frozen.json`: restáuralos desde el "
                       "ZIP de la entrega o tu respaldo antes de pensar en repetir la evaluación.")
        else:
            c = st.columns(2)
            split = c[0].selectbox("Conjunto", list(SPLITS), format_func=SPLITS.get)
            kind = c[1].radio("Umbral", ["validacion", "estandar"], horizontal=True,
                              format_func={"validacion": "Elegido en validación (oficial)", "estandar": "Estándar (0.5 o 0)"}.get)
            view = metrics[(metrics["split"] == split) & (metrics["umbral_tipo"] == kind)].sort_values("average_precision", ascending=False)
            st.markdown(f"**Fase:** final · **Conjunto:** {SPLITS[split]} · **n = {int(view['n'].iloc[0]):,}** · "
                        f"prevalencia de ataque {view['prevalencia_ataque'].iloc[0]:.1%} · campeón: "
                        f"**{frozen['modelos'][frozen['campeon']]['etiqueta']}** (elegido en validación, no en test)")
            table = view[["etiqueta", "umbral"] + list(METRIC_COLS)].rename(columns={"etiqueta": "Modelo", "umbral": "Umbral", **METRIC_COLS})
            st.dataframe(table, hide_index=True, use_container_width=True,
                         column_config={k: st.column_config.NumberColumn(format="%.4f") for k in table.columns[1:]})
            if split == "ajuste_resustitucion":
                st.caption("Resustitución: el modelo se evalúa sobre lo que ya vio. Sirve para diagnosticar sobreajuste, no para estimar desempeño.")
            long = view.melt("etiqueta", ["recall_ataque", "fpr", "f1_macro", "average_precision"], "metrica", "valor")
            long["metrica"] = long["metrica"].map(METRIC_COLS)
            st.altair_chart(alt.Chart(long).mark_bar(color=TEAL).encode(
                x=alt.X("valor:Q", title=None, scale=alt.Scale(domain=[0, 1])), y=alt.Y("etiqueta:N", sort="-x", title=None),
                tooltip=["etiqueta", alt.Tooltip("valor:Q", format=".4f")]).properties(height=260, width=230)
                .facet(alt.Facet("metrica:N", title=None), columns=4), use_container_width=True)

            curves = read_table("curves_test.csv")
            if curves is not None:
                st.markdown("#### Curvas en test")
                names = list(view["etiqueta"])
                pick = st.multiselect("Modelos", names, default=names[:4] + [n for n in names if "Dummy" in n][:1])
                cc = st.columns(2)
                for col, curve, xt, yt in [(cc[0], "roc", "FPR", "Recall (TPR)"), (cc[1], "pr", "Recall", "Precisión")]:
                    d = curves[(curves["curva"] == curve) & curves["etiqueta"].isin(pick)]
                    col.altair_chart(alt.Chart(d).mark_line().encode(
                        x=alt.X("x:Q", title=xt), y=alt.Y("y:Q", title=yt, scale=alt.Scale(domain=[0, 1])),
                        color=alt.Color("etiqueta:N", title=None, legend=alt.Legend(orient="bottom", columns=2)))
                        .properties(height=340, title="ROC" if curve == "roc" else "Precision-Recall"), use_container_width=True)
                st.caption(f"Referencia en PR: un clasificador sin información tiene precisión ≈ prevalencia "
                           f"({metrics.query('split == \"test\"')['prevalencia_ataque'].iloc[0]:.1%}).")

            st.markdown("#### Matriz de confusión")
            name = st.selectbox("Modelo", list(view["etiqueta"]))
            r = view[view["etiqueta"] == name].iloc[0]
            cm = pd.DataFrame({"Real": ["Normal", "Normal", "Ataque", "Ataque"], "Predicho": ["Normal", "Ataque"] * 2,
                               "n": [r["tn"], r["fp"], r["fn"], r["tp"]]})
            cm["prop"] = cm["n"] / cm.groupby("Real")["n"].transform("sum")
            cm["texto"] = cm.apply(lambda x: f"{x['prop']:.1%}  ({int(x['n']):,})", axis=1)
            base = alt.Chart(cm).encode(x=alt.X("Predicho:N", sort=["Normal", "Ataque"]), y=alt.Y("Real:N", sort=["Normal", "Ataque"]))
            st.altair_chart((base.mark_rect().encode(color=alt.Color("prop:Q", scale=alt.Scale(scheme="teals", domain=[0, 1]), title="proporción por clase real"))
                             + base.mark_text(fontSize=15, fontWeight="bold").encode(
                                 text="texto:N", color=alt.condition("datum.prop > 0.5", alt.value("#06202a"), alt.value("#e6edf7"))))
                            .properties(height=260, width=420, title="Normalizada por clase real (conteo absoluto entre paréntesis)"))
            fam = read_table("family_detection_test.csv")
            if fam is not None:
                st.markdown("#### Detección por familia en test (umbral oficial de cada modelo)")
                f = fam[fam["modelo"] == r["modelo"]].sort_values("tasa_deteccion")
                f["familia_n"] = f["familia"] + " (n=" + f["soporte"].astype(str) + ")"
                st.altair_chart(alt.Chart(f).mark_bar().encode(
                    x=alt.X("tasa_deteccion:Q", title="recall de ataque por familia (para Normal: especificidad)", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("familia_n:N", sort="x", title=None),
                    color=alt.condition("datum.familia == 'Normal'", alt.value(TEAL), alt.value(AMBER)),
                    tooltip=["familia", "soporte", alt.Tooltip("tasa_deteccion:Q", format=".4f")]).properties(height=300), use_container_width=True)

            sens = read_table("sensibilidad_coincidencias.csv")
            if sens is not None:
                st.markdown(f"#### Sensibilidad a registros repetidos entre train y test (auditoría de fugas) · {name}")
                s = sens[sens["modelo"] == r["modelo"]][["descripcion", "n", "prevalencia_ataque", "average_precision",
                                                         "f1_macro", "recall_ataque", "fpr", "roc_auc", "accuracy"]]
                st.dataframe(s.rename(columns={"descripcion": "Corte del test", "prevalencia_ataque": "Prevalencia", **METRIC_COLS}),
                             hide_index=True, use_container_width=True,
                             column_config={k: st.column_config.NumberColumn(format="%.4f")
                                            for k in ["Prevalencia"] + [METRIC_COLS[m] for m in METRIC_COLS if m in s]})
                st.caption("Cortes descriptivos del mismo test, ya evaluado, con el umbral oficial; no son un holdout nuevo. "
                           "«Aproximadas» = numéricas iguales redondeadas a 1 cifra significativa. La cifra oficial sigue siendo la del test completo.")

    with tab_bench:
        bench = read_table("search_binary_benchmark.csv")
        if bench is None:
            st.warning("Falta `results/search_binary_benchmark.csv`: restáuralo desde el ZIP de la entrega o tu respaldo.")
        else:
            ok = bench[bench["status"] == "ok"]
            best = ok.loc[ok.groupby("model")["mean_ap"].idxmax()].sort_values("mean_ap", ascending=False)
            st.markdown(f"**Fase:** exploratoria · **Datos:** muestra fija de {int(best['n_rows'].iloc[0]):,} filas de desarrollo · "
                        f"**{int(best['n_folds'].iloc[0])} folds** comunes · mejor configuración de cada modelo por AP de validación cruzada.")
            st.dataframe(best[["model", "mean_ap", "std_ap", "mean_roc_auc", "mean_f1_macro", "fit_s_mean", "score_s_mean", "params"]].rename(columns={
                "model": "Modelo", "mean_ap": "AP (media CV)", "std_ap": "AP (desv. entre folds)", "mean_roc_auc": "ROC-AUC",
                "mean_f1_macro": "F1 macro", "fit_s_mean": "Ajuste (s/fold)", "score_s_mean": "Puntuar (s/fold)", "params": "Hiperparámetros"}),
                hide_index=True, use_container_width=True)
            st.caption("No comparar directamente con la tabla final: tamaños de entrenamiento distintos. La desviación entre folds no es un intervalo de confianza.")

    with tab_abl:
        imb, sel = read_table("imbalance_final.csv"), read_table("selection_final.csv")
        if imb is None:
            st.warning("Faltan `results/imbalance_final.csv` o `selection_final.csv`: restáuralos desde el ZIP de la entrega o tu respaldo.")
        else:
            st.markdown("**Tratamiento del desbalance** (validación cruzada en desarrollo, umbral estándar)")
            st.dataframe(imb[["model", "variante", "mean_ap", "std_ap", "mean_f1_macro", "mean_recall_ataque", "mean_especificidad", "fit_s_mean"]],
                         hide_index=True, use_container_width=True)
        if sel is not None:
            st.markdown("**Selección de variables** (completo frente a 20 variables elegidas dentro de cada fold)")
            st.dataframe(sel[["model", "variante", "mean_ap", "std_ap", "mean_f1_macro", "fit_s_completo", "predict_ms_por_1000", "size_mb"]],
                         hide_index=True, use_container_width=True)

    with tab_mc:
        mc = read_json("results/metrics_multiclass.json")
        if mc is None:
            st.warning("Falta `results/metrics_multiclass.json`: restáuralo desde el ZIP de la entrega o tu respaldo.")
        else:
            name = st.selectbox("Modelo multiclase", list(mc["modelos"]), index=list(mc["modelos"]).index(mc["campeon"]))
            res = mc["modelos"][name]["test"]
            c = st.columns(4)
            for col, key, lab in zip(c, ["f1_macro", "f1_weighted", "accuracy", "roc_auc_ovr_macro"], ["F1 macro", "F1 ponderado", "Accuracy", "ROC-AUC OvR macro"]):
                col.metric(f"{lab} (test)", fmt(res.get(key)))
            st.caption(f"Elegido por F1 macro en validación: **{mc['campeon']}**. Objetivo: `attack_cat` (10 clases, Normal incluida).")
            per = pd.DataFrame(res["por_clase"]).T.reset_index(names="Familia")
            st.dataframe(per, hide_index=True, use_container_width=True)
            cm = pd.DataFrame(res["matriz_confusion"], index=res["clases"], columns=res["clases"])
            cmn = cm.div(cm.sum(axis=1), axis=0).reset_index(names="Real").melt("Real", var_name="Predicho", value_name="prop")
            st.altair_chart(alt.Chart(cmn).mark_rect().encode(
                x=alt.X("Predicho:N", sort=res["clases"]), y=alt.Y("Real:N", sort=res["clases"]),
                color=alt.Color("prop:Q", scale=alt.Scale(scheme="teals", domain=[0, 1]), title="proporción por clase real"),
                tooltip=["Real", "Predicho", alt.Tooltip("prop:Q", format=".3f")]).properties(height=420, title="Matriz de confusión normalizada por clase real (test)"),
                use_container_width=True)


# ----------------------------------------------------------------------------- 5. Explicar

def page_explicar():
    st.title("🔎 Explicar")
    frozen, pipe = require_model()
    info = champion_info(frozen)
    st.markdown("### Explicación global: ¿qué variables usa el modelo?")
    pi = read_table(f"permutation_importance_{frozen['perfil']}.csv")
    if pi is not None:
        top = pi.head(15)
        st.altair_chart(alt.Chart(top).mark_bar(color=TEAL).encode(
            x=alt.X("caida_ap_media:Q", title="caída de AP en validación al permutar la variable"),
            y=alt.Y("variable:N", sort="-x", title=None),
            tooltip=["variable", alt.Tooltip("caida_ap_media:Q", format=".5f"), alt.Tooltip("caida_ap_desv:Q", format=".5f")]).properties(height=380),
            use_container_width=True)
        st.caption("Importancia por permutación sobre la validación de decisión, por variable original. Con variables muy "
                   "correlacionadas la importancia se reparte y puede parecer menor. Describe al modelo; **no implica causalidad**.")

    st.divider()
    st.markdown("### Explicación local: un caso concreto")
    demo = get_demo()
    if demo is None:
        st.warning(DEMO_MISSING)
        return
    rows = demo[demo["escenario"] == "representativo"].reset_index(drop=True)
    X, y, fam, _ = validate_frame(rows, frozen)
    out = predict_frame(pipe, X, info["umbral_validacion"])
    kinds = {"✔ Ataque detectado": (y == 1) & (out["prediccion"] == 1), "✔ Normal correcto": (y == 0) & (out["prediccion"] == 0),
             "✖ Falsa alarma": (y == 0) & (out["prediccion"] == 1), "✖ Ataque no detectado": (y == 1) & (out["prediccion"] == 0)}
    c = st.columns([2, 3])
    kind = c[0].radio("Tipo de caso (registros reales de demo)", list(kinds), format_func=lambda k: f"{k} ({int(kinds[k].sum())})")
    idx = np.flatnonzero(kinds[kind].to_numpy())
    if not len(idx):
        st.info("No hay casos de este tipo en la muestra de demo.")
        return
    i = idx[c[1].slider("Caso", 1, len(idx), 1) - 1] if len(idx) > 1 else idx[0]
    c[1].markdown(f"**Score:** {out['score'].iloc[i]:.4f} ({info['tipo_score']}) · **umbral oficial:** {info['umbral_validacion']:.3f} · "
                  f"**predicción:** {out['clase_predicha'].iloc[i]} · **real:** {'ataque · ' + fam.iloc[i] if y.iloc[i] == 1 else 'normal'}")
    # Sensibilidad local: se sustituye cada variable por su valor típico en tráfico normal y se mide el cambio del score.
    ref = frozen["referencia_normal"]
    variants = pd.concat([X.iloc[[i]]] * len(PREDICTORS), ignore_index=True)
    for j, col in enumerate(PREDICTORS):
        variants.at[j, col] = ref[col]
    delta = out["score"].iloc[i] - continuous_scores(pipe, variants)[0]
    loc = pd.DataFrame({"variable": PREDICTORS, "efecto": delta, "valor del registro": X.iloc[i].astype(str).to_numpy(),
                        "valor típico normal": [str(ref[c]) for c in PREDICTORS]})
    loc = loc.reindex(loc["efecto"].abs().sort_values(ascending=False).index).head(10)
    cc = st.columns([3, 2])
    cc[0].altair_chart(alt.Chart(loc).mark_bar().encode(
        x=alt.X("efecto:Q", title="cambio del score atribuible al valor de esta variable"),
        y=alt.Y("variable:N", sort=None, title=None),
        color=alt.condition("datum.efecto > 0", alt.value(AMBER), alt.value(TEAL)),
        tooltip=["variable", "valor del registro", "valor típico normal", alt.Tooltip("efecto:Q", format=".4f")]).properties(height=330),
        use_container_width=True)
    cc[1].dataframe(loc[["variable", "valor del registro", "valor típico normal"]], hide_index=True, use_container_width=True, height=330)
    st.caption("Sensibilidad local por sustitución: score del registro menos score al reemplazar **una** variable por su valor "
               "típico en tráfico normal de desarrollo (mediana o moda). Ámbar empuja hacia «ataque»; teal, hacia «normal». Es una "
               "aproximación de una variable a la vez: ignora interacciones y no es una explicación causal.")


# ----------------------------------------------------------------------------- 6. Metodología

def page_metodologia():
    st.title("📚 Metodología")
    manifest, frozen = read_json("results/data_manifest.json"), find_frozen()
    st.markdown("### Procedencia de los datos")
    st.markdown("UNSW-NB15 (Moustafa y Slay, 2015), particiones oficiales de entrenamiento y prueba. "
                "Fuente: <https://research.unsw.edu.au/projects/unsw-nb15-dataset>")
    if manifest:
        st.dataframe(pd.DataFrame([{"Archivo": f["archivo"], "Filas": f.get("filas"), "Columnas": f.get("columnas"),
                                    "SHA-256": f.get("sha256", "")[:16] + "…"} for f in manifest["archivos"].values()]),
                     hide_index=True, use_container_width=True)
    st.markdown("""
### Protocolo
1. **Auditoría**: tipos, faltantes, duplicados y fugas. Se excluyen `id`, `label` y `attack_cat` de los predictores.
2. **Particiones**: el CSV *training* se divide en desarrollo (80 %) y validación de decisión (20 %), estratificado por familia y
   manteniendo juntos los registros con predictores idénticos. El CSV *testing* queda reservado.
3. **Búsqueda**: cada modelo se ajusta con validación cruzada sobre los **mismos folds** de desarrollo; métrica principal: Average Precision.
4. **Selección**: las mejores configuraciones se entrenan en desarrollo; el campeón y su umbral se eligen en validación.
5. **Congelación**: pipeline, umbral y política de métricas se fijan y se registran con hashes.
6. **Evaluación final**: una sola pasada sobre test con lo congelado.
7. **Sensibilidad (posterior, sin decidir nada)**: las mismas predicciones, sin las filas de test cuyos 42 predictores
   coinciden con alguna fila de *training*. La cifra oficial sigue siendo la del test completo (reporte, sección 6.5).

### Métricas (ataque = clase positiva)
| Métrica | Definición | Para qué sirve |
|---|---|---|
| Recall de ataque | TP / (TP + FN) | Qué fracción de los ataques se detecta |
| Precisión de ataque | TP / (TP + FP) | Qué fracción de las alertas es real |
| FPR | FP / (FP + TN) | Falsas alarmas sobre el tráfico normal |
| F1 macro / ponderado | Media de F1 por clase, simple o ponderada por soporte | Macro trata igual a ambas clases |
| ROC-AUC | Probabilidad de ordenar un ataque por encima de un normal | No depende del umbral |
| Average Precision (AP) | Σ (Rₙ − Rₙ₋₁)·Pₙ sobre la curva precisión-recall | Calidad del ordenamiento centrada en la clase positiva |

Accuracy sola no basta: con 68 % de ataques en entrenamiento, predecir siempre «ataque» ya acierta el 68 %.
""")
    if frozen:
        st.markdown("### Reglas congeladas")
        st.markdown(f"- **Campeón:** {frozen['regla_campeon']}.\n- **Umbral:** {frozen['regla_umbral']}.\n"
                    f"- **Semilla:** {frozen['semilla']} · **scikit-learn** {frozen['versiones']['scikit-learn']} · "
                    f"**Python** {frozen['versiones']['python']}.")
    pdf = ROOT / "reports" / "reporte_tecnico.pdf"
    if pdf.exists():
        st.download_button("⬇ Descargar el reporte técnico (PDF)", pdf.read_bytes(), "reporte_tecnico.pdf", "application/pdf")
    else:
        st.info("Falta `reports/reporte_tecnico.pdf`: restáuralo desde el ZIP de la entrega; `--stage report` lo regenera en segundos a partir de `results/`.")


pages = [st.Page(page_resumen, title="Resumen", icon="🛡️", url_path="resumen", default=True),
         st.Page(page_monitor, title="Monitor", icon="📡", url_path="monitor"),
         st.Page(page_csv, title="Analizar CSV", icon="📄", url_path="csv"),
         st.Page(page_comparar, title="Comparar modelos", icon="📊", url_path="comparar"),
         st.Page(page_explicar, title="Explicar", icon="🔎", url_path="explicar"),
         st.Page(page_metodologia, title="Metodología", icon="📚", url_path="metodologia")]
if __name__ == "__main__":   # `streamlit run` ejecuta este archivo como __main__; las pruebas importan las páginas
    st.navigation(pages).run()
