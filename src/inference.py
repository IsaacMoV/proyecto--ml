"""Inferencia con el pipeline congelado: carga segura, validación de esquema y predicción.

La app y la línea de comandos usan exactamente estas funciones, por lo que predicen igual.
"""
from __future__ import annotations

import csv
import io
import json
import time

import joblib
import numpy as np
import pandas as pd

from .data import CATEGORICAL, FAMILY, ID_COL, LABEL, NUMERIC, PREDICTORS, ROOT, log, sha256, write_json
from .evaluation import binary_metrics, predict_at
from .models import continuous_scores

PROFILE_PRIORITY = ["final", "benchmark", "smoke"]
DEMO_MAX_ROWS = 1000
# Los artefactos ya existen y van en la entrega: lo primero es restaurarlos; reentrenar es el último recurso.
RESTORE_HINT = ("Restaura ese archivo desde el ZIP de la entrega (entrega/sentinel_entrega.zip), tu repositorio "
                "o tu respaldo. Solo si no existe ninguna copia habría que regenerarlo con las etapas `tune`, "
                "`freeze` y `evaluate` (unas 2.5 horas), y eso produciría una ejecución nueva, no la entregada.")


class SchemaError(ValueError):
    """El archivo no es compatible con el esquema entrenado."""


def find_frozen() -> dict | None:
    """Protocolo congelado disponible (final si existe; si no, uno de prueba claramente marcado)."""
    for profile in PROFILE_PRIORITY:
        path = ROOT / "artifacts" / profile / "frozen.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def load_champion(frozen: dict):
    """Carga únicamente el artefacto propio registrado en frozen.json, verificando su hash."""
    path = ROOT / frozen["campeon_archivo"]
    if not path.exists():
        raise FileNotFoundError(f"Falta {frozen['campeon_archivo']}. {RESTORE_HINT}")
    if sha256(path) != frozen["campeon_sha256"]:
        raise RuntimeError(f"{frozen['campeon_archivo']} no coincide con el hash registrado en frozen.json; "
                           f"no se carga. {RESTORE_HINT}")
    return joblib.load(path)


def read_user_csv(raw: bytes, max_rows: int) -> pd.DataFrame:
    """Lee un CSV subido (en memoria, sin guardarlo) comprobando cabecera y límite de filas."""
    text = raw.decode("utf-8-sig", errors="replace")
    header = next(csv.reader(io.StringIO(text.split("\n", 1)[0])), [])
    header = [h.strip() for h in header]
    dup = sorted({h for h in header if header.count(h) > 1})
    if dup:
        raise SchemaError(f"Columnas duplicadas en la cabecera: {dup}.")
    try:
        df = pd.read_csv(io.StringIO(text), skipinitialspace=True)
    except Exception as exc:
        raise SchemaError(f"No se pudo leer como CSV separado por comas: {exc}") from exc
    df.columns = [str(c).strip() for c in df.columns]
    if df.empty:
        raise SchemaError("El archivo no contiene filas.")
    if len(df) > max_rows:
        raise SchemaError(f"El archivo tiene {len(df)} filas; el límite es {max_rows}.")
    return df


def validate_frame(df: pd.DataFrame, frozen: dict) -> tuple[pd.DataFrame, pd.Series | None, pd.Series | None, list[str]]:
    """Devuelve (X con el esquema entrenado, label o None, familia o None, avisos).

    Las etiquetas se separan aquí y nunca llegan al modelo.
    """
    notes: list[str] = []
    dup = sorted(set(df.columns[df.columns.duplicated()]))
    if dup:
        raise SchemaError(f"Columnas duplicadas: {dup}.")
    missing = [c for c in PREDICTORS if c not in df.columns]
    if missing:
        raise SchemaError(f"Faltan {len(missing)} columnas del esquema entrenado: {missing}. "
                          "Se necesitan las mismas columnas y unidades que las particiones de UNSW-NB15.")
    extra = [c for c in df.columns if c not in PREDICTORS and c not in (LABEL, FAMILY, ID_COL)]
    if extra:
        notes.append(f"Se ignoran {len(extra)} columnas ajenas al esquema: {extra[:8]}{'…' if len(extra) > 8 else ''}.")

    X = df[PREDICTORS].copy()  # reordena por nombre
    bad = {}
    for col in NUMERIC:
        conv = pd.to_numeric(X[col], errors="coerce")
        n_bad = int((conv.isna() & X[col].notna()).sum())
        if n_bad:
            bad[col] = n_bad
        X[col] = conv.astype(float)
    if bad:
        raise SchemaError(f"Valores no numéricos en columnas numéricas (columna: filas): {bad}.")
    num = X[NUMERIC].to_numpy()
    if np.isinf(num).any():
        raise SchemaError("Hay valores infinitos en columnas numéricas.")
    neg = [c for c in NUMERIC if (X[c] < 0).any()]
    if neg:
        raise SchemaError(f"Valores negativos imposibles en: {neg}. Revisa unidades y origen del archivo.")
    n_nan = int(np.isnan(num).sum())
    if n_nan:
        notes.append(f"{n_nan} celdas numéricas vacías: el pipeline las trata con lo aprendido en entrenamiento "
                     "(mediana o manejo nativo de faltantes).")
    for col in CATEGORICAL:
        X[col] = X[col].where(X[col].isna(), X[col].astype(str).str.strip()).astype(object)
        unseen = X[col].dropna()[~X[col].dropna().isin(frozen["categorias_vistas"][col])]
        if len(unseen):
            notes.append(f"`{col}`: {len(unseen)} filas con categorías no vistas en entrenamiento "
                         f"({sorted(unseen.unique())[:6]}); el pipeline las trata como desconocidas.")
        if X[col].isna().any():
            notes.append(f"`{col}`: {int(X[col].isna().sum())} valores vacíos tratados como desconocidos.")

    y = fam = None
    if LABEL in df.columns:
        lab = pd.to_numeric(df[LABEL], errors="coerce")
        if lab.isin([0, 1]).all():
            y = lab.astype(int)
        else:
            notes.append("La columna `label` no es 0/1 en todas las filas: se ignora para evaluar.")
    if FAMILY in df.columns:
        fam = df[FAMILY].astype(str).str.strip()
    return X, y, fam, notes


def predict_frame(pipe, X: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Score continuo y clase predicha (1 = ataque si score >= umbral)."""
    score, _ = continuous_scores(pipe, X)
    pred = predict_at(score, threshold)
    return pd.DataFrame({"score": score, "prediccion": pred,
                         "clase_predicha": np.where(pred == 1, "ataque", "normal")}, index=X.index)


def run_demo(max_rows: int = DEMO_MAX_ROWS) -> dict:
    """Etapa `demo`: el campeón congelado predice sobre registros reales de data/demo. No ajusta nada.

    Solo carga y predice: no hay fit, búsqueda, congelación ni evaluación en test. Escribe en revision/demo.
    """
    out = ROOT / "revision" / "demo"
    frozen = find_frozen()
    if frozen is None:
        raise FileNotFoundError(f"Falta artifacts/final/frozen.json. {RESTORE_HINT}")
    pipe = load_champion(frozen)                      # verifica el SHA-256 antes de cargar
    csv_path = ROOT / "data" / "demo" / "demo_records.csv"
    meta_path = csv_path.with_suffix(".json")
    if not (csv_path.exists() and meta_path.exists()):
        raise FileNotFoundError(f"Faltan data/demo/demo_records.csv o su .json. {RESTORE_HINT}")
    if sha256(csv_path) != json.loads(meta_path.read_text(encoding="utf-8"))["sha256"]:
        raise RuntimeError(f"data/demo/demo_records.csv no coincide con el hash de su .json. {RESTORE_HINT}")
    # Escenario representativo: muestra aleatoria de test sin coincidencias con entrenamiento, en orden aleatorio.
    rows = pd.read_csv(csv_path).query("escenario == 'representativo'").head(max_rows).reset_index(drop=True)
    X, y, fam, notes = validate_frame(rows, frozen)   # las etiquetas se separan aquí y no llegan al modelo
    info = frozen["modelos"][frozen["campeon"]]
    thr = info["umbral_validacion"]
    t0 = time.perf_counter()
    pred = predict_frame(pipe, X, thr)
    seconds = time.perf_counter() - t0
    metrics = binary_metrics(y, pred["score"], thr)

    table = pd.concat([rows[["id_test"]], pred], axis=1).assign(label_real=y, familia_real=fam)
    table["resultado"] = np.select(
        [(y == 1) & (pred["prediccion"] == 1), (y == 0) & (pred["prediccion"] == 0), (y == 0) & (pred["prediccion"] == 1)],
        ["ataque detectado (TP)", "normal correcto (TN)", "falsa alarma (FP)"], "ataque no detectado (FN)")
    examples = table.groupby("resultado", sort=True).head(2).sort_values("resultado")
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "predicciones.csv", index=False)
    examples.to_csv(out / "ejemplos.csv", index=False)
    summary = {
        "alcance": f"Resultados de una MUESTRA de {len(rows)} registros de demo (escenario representativo de "
                   "data/demo/demo_records.csv). No son las métricas del test completo: esas están en "
                   "results/metrics_final.csv.",
        "perfil": frozen["perfil"], "es_resultado_final": frozen["es_resultado_final"],
        "campeon": frozen["campeon"], "modelo": info["etiqueta"], "campeon_sha256_verificado": frozen["campeon_sha256"],
        "umbral": thr, "tipo_score": info["tipo_score"], "n": len(rows),
        "segundos_prediccion": round(seconds, 4), "ms_por_1000": round(1e6 * seconds / len(rows), 2),
        "metricas_muestra": metrics, "avisos": notes,
    }
    write_json(out / "resumen.json", summary)

    if not frozen["es_resultado_final"]:
        log.warning("Modelo de prueba (perfil «%s»): no es el resultado final.", frozen["perfil"])
    log.info("Campeón: %s · hash verificado (%s…) · umbral %.4g sobre %s", info["etiqueta"],
             frozen["campeon_sha256"][:12], thr, info["tipo_score"])
    log.info("Predicción de %d registros reales en %.3f s (%.1f ms por 1,000)", len(rows), seconds,
             summary["ms_por_1000"])
    log.info("MÉTRICAS DE LA MUESTRA DE DEMO (n=%d; no del test completo): accuracy=%.4f  F1 macro=%.4f  "
             "recall ataque=%.4f  precisión ataque=%.4f  FPR=%.4f  ROC-AUC=%.4f  AP=%.4f", len(rows),
             *(metrics[k] for k in ("accuracy", "f1_macro", "recall_ataque", "precision_ataque", "fpr",
                                    "roc_auc", "average_precision")))
    log.info("Matriz de la muestra: TP=%d  TN=%d  FP=%d  FN=%d", metrics["tp"], metrics["tn"], metrics["fp"], metrics["fn"])
    log.info("Ejemplos:\n%s", examples[["id_test", "familia_real", "score", "clase_predicha", "resultado"]]
             .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    log.info("Salidas en %s", out.relative_to(ROOT))
    return summary
