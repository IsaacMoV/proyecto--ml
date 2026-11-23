#!/usr/bin/env python
"""Exploración: ¿cuánto cambia el MLP si su early stopping respeta los duplicados? Solo desarrollo; no es un resultado.

    python auditoria_leakage/scripts/06_mlp_early_stopping_exploratorio.py     (presupuesto: menos de 3 minutos)

Compara, sobre la misma muestra de 30,000 filas de desarrollo y los mismos 3 folds agrupados, el MLP del proyecto
(early stopping de scikit-learn, partición interna sin grupos) con la variante corregida de
auditoria_leakage/correccion/mlp_agrupado.py, con los hiperparámetros congelados. No usa validación de decisión ni test.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from _comun import ROOT, datos, frozen, guardar, splits
sys.path.insert(0, str(ROOT / "auditoria_leakage"))
from correccion.mlp_agrupado import GroupedEarlyStoppingMLP
from src.data import FAMILY, LABEL, PREDICTORS, make_folds
from src.experiments import _decode
from src.models import build_pipeline
from src.preprocessing import make_preprocessor

t0 = time.time()
cfg, train, _ = datos()
dev, _ = splits()
params = _decode(json.dumps(frozen()["modelos"]["mlp"]["params"]))
idx, _ = train_test_split(dev, train_size=30_000, stratify=train[FAMILY].iloc[dev], random_state=cfg["seed"])
df = train.iloc[np.sort(idx)].reset_index(drop=True)
X, y = df[PREDICTORS], df[LABEL].to_numpy()
folds = make_folds(df, 3, cfg["seed"])
scoring = {"ap": "average_precision", "roc": "roc_auc", "f1_macro": "f1_macro"}
variants = {
    "proyecto (partición interna sin grupos)": build_pipeline("mlp", cfg["seed"], params, cfg["onehot_min_frequency"]),
    "corregido (partición interna por grupos)": Pipeline([("prep", make_preprocessor("scaled", cfg["onehot_min_frequency"])),
                                                         ("clf", GroupedEarlyStoppingMLP(random_state=cfg["seed"], **params))]),
}
res = {"filas": len(df), "folds": 3, "params": params, "variantes": {}}
for name, pipe in variants.items():
    cv = cross_validate(pipe, X, y, cv=folds, scoring=scoring, n_jobs=3, return_estimator=True)
    res["variantes"][name] = {**{k: [round(float(v), 5) for v in cv[f"test_{k}"]] for k in scoring},
                              "ap_media": float(cv["test_ap"].mean()),
                              "epocas": [int(e[-1].n_iter_) for e in cv["estimator"]],
                              "mejor_accuracy_interna": [round(float(e[-1].best_validation_score_), 5) for e in cv["estimator"]]}
    print(name, res["variantes"][name])
res["lectura"] = ("Exploratorio, una semilla, muestra de 30,000 filas. La accuracy interna del proyecto está medida con gemelos en el "
                  "entrenamiento interno; la de la variante corregida, sin ellos. Las métricas de los folds externos son honestas en ambos casos.")
res["segundos"] = round(time.time() - t0, 1)
guardar("06_mlp_early_stopping_exploratorio.json", res)
