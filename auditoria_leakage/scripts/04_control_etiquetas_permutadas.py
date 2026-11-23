#!/usr/bin/env python
"""Control con etiquetas permutadas, SOLO dentro del conjunto de desarrollo. Diagnóstico, no resultado.

    python auditoria_leakage/scripts/04_control_etiquetas_permutadas.py      (presupuesto: menos de 2 minutos)

Si el pipeline filtrara la etiqueta (por una columna, un índice, un join o el preprocesamiento), con etiquetas
barajadas la validación cruzada seguiría por encima del azar. Se repite TODO el pipeline (preprocesamiento + modelo)
dentro de cada fold. No usa la validación de decisión ni test.

A. Etiquetas reales, folds agrupados (referencia).
B. Etiquetas barajadas fila a fila, folds agrupados: se espera ROC-AUC ≈ 0.5 y AP ≈ prevalencia.
C. Control positivo de duplicados: una etiqueta aleatoria POR GRUPO de predictores idénticos (los gemelos comparten
   etiqueta, pero la etiqueta no depende de los predictores). Con folds agrupados debe dar azar; con folds NO
   agrupados un modelo que memoriza queda por encima del azar. Demuestra que el control detecta la fuga por
   duplicados y que los folds agrupados la evitan.

Que B dé azar no garantiza ausencia de fugas (p. ej. no detecta selección adaptativa con test).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from _comun import Chequeos, datos, frozen, guardar, splits
from src.data import FAMILY, LABEL, PREDICTORS, make_folds, predictor_hash
from src.experiments import _decode
from src.models import build_pipeline

C = Chequeos()
t0 = time.time()
cfg, train, _ = datos()
dev, _ = splits()
fz = frozen()
SEED, N, FOLDS = cfg["seed"], 20_000, 3
idx, _ = train_test_split(dev, train_size=N, stratify=train[FAMILY].iloc[dev], random_state=SEED)
df = train.iloc[np.sort(idx)].reset_index(drop=True)
X, y = df[PREDICTORS], df[LABEL].to_numpy()
grouped = make_folds(df, FOLDS, SEED)
rng = np.random.default_rng(SEED)
y_perm = rng.permutation(y)
h = predictor_hash(df)
_, inv = np.unique(h, return_inverse=True)
y_group = (rng.random(inv.max() + 1) < y.mean()).astype(int)[inv]          # una etiqueta aleatoria por grupo
ungrouped = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(X, y_group))
res = {"filas": N, "folds": FOLDS, "prevalencia": float(y.mean()), "filas_con_gemelo_en_la_muestra": int(pd.Series(h).duplicated(keep=False).sum()),
       "resultados": []}


def cv(name, params, target, folds, label):
    pipe = build_pipeline(name, SEED, params, cfg["onehot_min_frequency"])
    out = cross_validate(pipe, X, target, cv=folds, scoring={"ap": "average_precision", "roc": "roc_auc"}, n_jobs=cfg["n_jobs"])
    row = {"condicion": label, "modelo": name, "roc_auc": float(out["test_roc"].mean()), "ap": float(out["test_ap"].mean()),
           "prevalencia_objetivo": float(np.mean(target))}
    res["resultados"].append(row)
    print(f"{label:55s} {name:7s} ROC-AUC={row['roc_auc']:.4f}  AP={row['ap']:.4f}  (prevalencia {row['prevalencia_objetivo']:.4f})")
    return row


for name in ("logreg", "tree", "hgb", fz["campeon"]):
    params = _decode(json.dumps(fz["modelos"][name]["params"]))
    a = cv(name, params, y, grouped, "A. etiquetas reales, folds agrupados")
    b = cv(name, params, y_perm, grouped, "B. etiquetas barajadas, folds agrupados")
    C.ok(f"[{name}] con etiquetas barajadas la CV queda en el azar", abs(b["roc_auc"] - 0.5) < 0.03 and b["ap"] < b["prevalencia_objetivo"] + 0.03,
         f"ROC-AUC {b['roc_auc']:.3f}, AP {b['ap']:.3f}; con etiquetas reales ROC-AUC {a['roc_auc']:.3f}")

memo = {"max_depth": None, "min_samples_leaf": 1, "class_weight": None}        # árbol que memoriza
g = cv("tree", memo, y_group, grouped, "C1. etiqueta aleatoria por grupo, folds agrupados")
u = cv("tree", memo, y_group, ungrouped, "C2. etiqueta aleatoria por grupo, folds NO agrupados")
C.ok("Control positivo: sin agrupar, los duplicados inflan la CV; agrupando, no", u["roc_auc"] > 0.6 and abs(g["roc_auc"] - 0.5) < 0.03,
     f"ROC-AUC sin agrupar {u['roc_auc']:.3f}; agrupando {g['roc_auc']:.3f}")
res["segundos"] = round(time.time() - t0, 1)
res["comprobaciones"] = C.filas
guardar("04_control_etiquetas_permutadas.json", res)
print(f"{res['segundos']} s")
raise SystemExit(C.salir())
