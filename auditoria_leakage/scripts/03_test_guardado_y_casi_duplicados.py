#!/usr/bin/env python
"""Sensibilidad a coincidencias usando SOLO las predicciones de test ya guardadas. No ajusta ni reevalúa modelos.

    python auditoria_leakage/scripts/03_test_guardado_y_casi_duplicados.py

Los subconjuntos de test que aparecen aquí NO son un test nuevo ni independiente: son cortes descriptivos de un
conjunto ya examinado. Sirven para medir cuánto dependen las cifras de los registros repetidos.

CRITERIO DE CASI-DUPLICADO, fijado antes de ejecutar y no ajustado después:
  representación = las 3 categóricas tal cual + cada una de las 39 numéricas redondeada a k cifras significativas;
  una fila de test es «casi duplicada» si esa representación coincide con la de alguna fila del CSV training.
  Nivel N2: k = 2.  Nivel N1: k = 1, unido con N2 (más laxo).
No se aprende ninguna escala (el redondeo es por valor), no hay comparación cuadrática (es una unión por hash) y
el criterio no usa etiquetas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from _comun import ROOT, Chequeos, datos, frozen, guardar, splits
from src.data import CATEGORICAL, LABEL, NUMERIC, PREDICTORS, predictor_hash
from src.evaluation import binary_metrics

C = Chequeos()
cfg, train, test = datos()
dev, val = splits()
fz = frozen()
preds = pd.read_csv(ROOT / "results" / "predictions_test.csv.gz")
mf = pd.read_csv(ROOT / "results" / "metrics_final.csv")
C.ok("predictions_test.csv.gz está alineado con el CSV de test (id y label)",
     np.array_equal(preds["id"].to_numpy(), test["id"].to_numpy()) and np.array_equal(preds[LABEL].to_numpy(), test[LABEL].to_numpy()))
h_tr, h_te = predictor_hash(train), predictor_hash(test)
exact = np.isin(h_te, h_tr)
C.ok("La columna coincide_con_train guardada == coincidencias recalculadas", np.array_equal(exact, preds["coincide_con_train"].to_numpy()))

worst = 0.0
for k, v in fz["modelos"].items():
    for kind in ("estandar", "validacion"):
        m = binary_metrics(preds[LABEL][~exact], preds[f"score_{k}"][~exact], v[f"umbral_{kind}"])
        r = mf[(mf.modelo == k) & (mf.split == "test_sin_coincidencias") & (mf.umbral_tipo == kind)].iloc[0]
        worst = max(worst, max(abs(m[x] - r[x]) for x in m if not np.isnan(m[x])))
C.ok("metrics_final[test_sin_coincidencias] se reproduce desde las predicciones guardadas (15 modelos, 2 umbrales)", worst == 0, worst)


def rounded_hash(df: pd.DataFrame, sig: int) -> np.ndarray:
    out = df[CATEGORICAL].copy()
    for c in NUMERIC:
        u = pd.unique(df[c])
        out[c] = df[c].map(dict(zip(u, [f"{x:.{sig - 1}e}" for x in u])))
    return pd.util.hash_pandas_object(out, index=False).to_numpy()


near = {}
for tag, sig in (("N2", 2), ("N1", 1)):
    near[tag] = np.isin(rounded_hash(test, sig), rounded_hash(train, sig))
# Redondear a 1 cifra no es un engrosamiento exacto de redondear a 2 (2.45 y 2.54 coinciden a 2 cifras y no a 1).
# Corrección técnica hecha tras la primera ejecución, declarada: N1 se toma como N1 ∪ N2 para que los niveles
# queden anidados. No cambia el criterio de similitud ni se eligió mirando métricas.
res_n1_no_anidadas = int((near["N2"] & ~near["N1"]).sum())
near["N1"] = near["N1"] | near["N2"]
C.ok("Los niveles están anidados: exacto ⊂ N2 ⊂ N1", (near["N2"][exact]).all() and (near["N1"][near["N2"]]).all(),
     f"{res_n1_no_anidadas} filas N2 no eran N1 antes de unir los niveles")

lab_tr = train.assign(_h=h_tr).groupby("_h")[LABEL].agg(["min", "max"])
j = pd.DataFrame({"_h": h_te, LABEL: test[LABEL]}).join(lab_tr, on="_h")
same = exact & (j["min"] == j["max"]).to_numpy() & (j[LABEL] == j["min"]).to_numpy()
strata = {
    "test_oficial_completo": np.ones(len(test), bool),
    "sin_coincidencias_exactas": ~exact,
    "sin_exactas_ni_casi_duplicados_N2": ~near["N2"],
    "sin_exactas_ni_casi_duplicados_N1": ~near["N1"],
    "solo_coincidencias_exactas": exact,
    "exactas_con_etiqueta_coherente_con_train": same,
    "exactas_con_etiqueta_distinta_o_mixta_en_train": exact & ~same,
    "exactas_con_desarrollo (lo que el modelo sí vio)": np.isin(h_te, h_tr[dev]),
    "exactas_solo_con_validacion": np.isin(h_te, h_tr[val]) & ~np.isin(h_te, h_tr[dev]),
    "casi_duplicados_N2_no_exactos": near["N2"] & ~exact,
    "casi_duplicados_N1_no_N2": near["N1"] & ~near["N2"],
}
keys = ["n", "prevalencia_ataque", "accuracy", "f1_macro", "recall_ataque", "fpr", "roc_auc", "average_precision"]
res = {"criterio_casi_duplicado": __doc__.split("CRITERIO")[1].strip(), "estratos": {}}
for model in (fz["campeon"], "rf", "logreg", "dummy"):
    thr = fz["modelos"][model]["umbral_validacion"]
    res["estratos"][model] = {s: {k: binary_metrics(preds[LABEL][m], preds[f"score_{model}"][m], thr)[k] for k in keys}
                              for s, m in strata.items()}
res["advertencia"] = ("Cortes descriptivos del test ya evaluado; ninguno es un holdout nuevo. El criterio de casi-duplicado se fijó "
                      "antes de ver estos números y no se ajustó.")
res["comprobaciones"] = C.filas
guardar("03_test_guardado_y_casi_duplicados.json", res)
t = pd.DataFrame(res["estratos"][fz["campeon"]]).T
print(f"\nCampeón ({fz['campeon']}), umbral de validación:\n", t.round(4).to_string())
print("\nRandom Forest:\n", pd.DataFrame(res["estratos"]["rf"]).T[["n", "f1_macro", "fpr", "average_precision"]].round(4).to_string())
raise SystemExit(C.salir())
