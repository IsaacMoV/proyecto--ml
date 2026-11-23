#!/usr/bin/env python
"""Auditoría de particiones con los datos reales. No ajusta ningún modelo.

    python auditoria_leakage/scripts/01_particiones_y_coincidencias.py

Comprueba: colisiones del hash de predictores (hash igual <=> predictores iguales), coincidencias train-test por
igualdad exacta (no por hash), relación de etiquetas en las coincidencias, aislamiento desarrollo/validación y de
cada fold de cada perfil, regenerabilidad de muestras y folds con el código actual, orden de filas, y la partición
interna del early stopping del MLP (simulada con la misma función que usa scikit-learn).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from _comun import ROOT, Chequeos, datos, guardar, splits
from src.data import FAMILY, ID_COL, LABEL, PREDICTORS, make_folds, predictor_hash

C = Chequeos()
cfg, train, test = datos()
dev, val = splits()
h_tr, h_te = predictor_hash(train), predictor_hash(test)
res: dict = {}

# ---------------------------------------------------------------- 1. hash <=> igualdad exacta
both = pd.concat([train[PREDICTORS], test[PREDICTORS]], ignore_index=True)
n_exact = len(both.drop_duplicates())
n_hash = len(np.unique(np.r_[h_tr, h_te]))
C.ok("Hash de predictores sin colisiones (train ∪ test)", n_exact == n_hash,
     f"{n_exact:,} combinaciones exactas distintas y {n_hash:,} hashes distintos")
res["combinaciones_unicas_train_union_test"] = {"exactas": n_exact, "hashes": n_hash}
res["train"] = {"filas": len(train), "combinaciones_unicas": int(len(np.unique(h_tr))),
                "filas_repetidas": int(pd.Series(h_tr).duplicated().sum())}
res["test"] = {"filas": len(test), "combinaciones_unicas": int(len(np.unique(h_te))),
               "filas_repetidas": int(pd.Series(h_te).duplicated().sum())}

# ---------------------------------------------------------------- 2. coincidencias train-test
# Cálculo independiente del hash: unión exacta sobre las 42 columnas de predictores.
uniq_tr = train[PREDICTORS].drop_duplicates()
m = test[PREDICTORS].merge(uniq_tr, how="left", on=PREDICTORS, indicator=True)
ov_exact = (m["_merge"] == "both").to_numpy()
ov_hash = np.isin(h_te, h_tr)
C.ok("Coincidencias train-test: igualdad exacta == hash", np.array_equal(ov_exact, ov_hash),
     f"{int(ov_exact.sum()):,} filas de test por igualdad exacta; {int(ov_hash.sum()):,} por hash")
C.ok("Son las 8,541 reportadas", int(ov_exact.sum()) == 8541, int(ov_exact.sum()))

lab_tr = train.assign(_h=h_tr).groupby("_h")[LABEL].agg(["min", "max", "size"])
fam_tr = train.assign(_h=h_tr).groupby("_h")[FAMILY].agg(lambda s: "|".join(sorted(set(s))))
t = test.loc[ov_hash, [LABEL, FAMILY]].assign(_h=h_te[ov_hash]).join(lab_tr, on="_h").join(fam_tr.rename("fam_tr"), on="_h")
same = (t["min"] == t["max"]) & (t[LABEL] == t["min"])
mixed = t["min"] != t["max"]
opposite = (t["min"] == t["max"]) & (t[LABEL] != t["min"])
# Intersección de filas completas: predictores + label + attack_cat idénticos a alguna fila de train.
full_cols = PREDICTORS + [LABEL, FAMILY]
mf = test[full_cols].merge(train[full_cols].drop_duplicates(), how="left", on=full_cols, indicator=True)
res["coincidencias_train_test"] = {
    "como_se_calcula": "fila de test cuyos 42 predictores son idénticos (igualdad exacta de valores) a los de al menos "
                       "una fila del CSV training completo (desarrollo + validación). No interviene label, attack_cat ni id.",
    "filas_test": int(ov_exact.sum()), "proporcion_test": float(ov_exact.mean()),
    "combinaciones_distintas_implicadas": int(len(np.unique(h_te[ov_hash]))),
    "de_ellas_ataque_en_test": int(test.loc[ov_hash, LABEL].sum()),
    "etiqueta_test_igual_a_la_unica_de_train": int(same.sum()),
    "grupo_de_train_con_ambas_etiquetas": int(mixed.sum()),
    "etiqueta_test_opuesta_a_la_unica_de_train": int(opposite.sum()),
    "con_alguna_etiqueta_distinta_en_train (mixto + opuesta)": int((mixed | opposite).sum()),
    "familia_test_no_aparece_en_el_grupo_de_train": int(sum(f not in ft.split("|") for f, ft in zip(t[FAMILY], t["fam_tr"]))),
    "filas_test_identicas_en_predictores_label_y_familia": int((mf["_merge"] == "both").sum()),
    "coincide_con_desarrollo": int(np.isin(h_te, h_tr[dev]).sum()),
    "coincide_solo_con_validacion": int((np.isin(h_te, h_tr[val]) & ~np.isin(h_te, h_tr[dev])).sum()),
    "nota_id": "`id` es el número de fila dentro de cada CSV (1..n en ambos); no identifica una observación entre archivos, "
               "así que la intersección por id no significa nada.",
}
C.ok("Coincidencias con etiqueta distinta en train == 524 (audit.json)",
     res["coincidencias_train_test"]["con_alguna_etiqueta_distinta_en_train (mixto + opuesta)"] == 524,
     res["coincidencias_train_test"]["con_alguna_etiqueta_distinta_en_train (mixto + opuesta)"])

# ---------------------------------------------------------------- 3. desarrollo / validación
C.ok("dev y val disjuntos y cubren el CSV training", not np.intersect1d(dev, val).size and len(dev) + len(val) == len(train),
     f"dev {len(dev):,}, val {len(val):,}")
cross = np.intersect1d(h_tr[dev], h_tr[val]).size
C.ok("Ningún grupo de predictores idénticos cruza dev/val", cross == 0, f"{cross} grupos cruzan")
g = train.assign(_h=h_tr)
conf = g.groupby("_h")[LABEL].nunique()
conf_groups = conf[conf > 1].index
res["dev_val"] = {
    "dev": len(dev), "val": len(val), "grupos_que_cruzan": int(cross),
    "prevalencia_dev": float(train[LABEL].iloc[dev].mean()), "prevalencia_val": float(train[LABEL].iloc[val].mean()),
    "grupos_con_etiquetas_en_conflicto_en_train": int(len(conf_groups)),
    "filas_en_grupos_con_conflicto": {"dev": int(np.isin(h_tr[dev], conf_groups).sum()), "val": int(np.isin(h_tr[val], conf_groups).sum())},
    "familias_val_vs_dev_max_dif_proporcion": float((train[FAMILY].iloc[dev].value_counts(normalize=True)
                                                     - train[FAMILY].iloc[val].value_counts(normalize=True)).abs().max()),
}

# ---------------------------------------------------------------- 4. folds de cada perfil
res["perfiles"] = {}
archivos = {f"{p}_{k}f": ROOT / "artifacts" / f"folds_{p}_{k}f.npz"
            for p, k in [("smoke", 2), ("pilot", 3), ("benchmark", 3), ("final", 3), ("final", 5)]}
archivos["quick_2f"] = ROOT / "revision" / "quick" / "folds_quick_2f.npz"
for tag, path in archivos.items():
    if not path.exists():
        res["perfiles"][tag] = "archivo ausente en esta copia"
        continue
    profile, k = tag.rsplit("_", 1)[0], int(tag[-2])
    f = np.load(path)
    rows, fold = f["train_row"], f["fold"]
    hs = h_tr[rows]
    crossing = sum(np.intersect1d(hs[fold == a], hs[fold != a]).size for a in range(k))
    # Regeneración con el código actual (misma lógica que src.data.dev_data, sin escribir nada).
    idx = dev
    n = cfg["profiles"][profile].get("sample_rows")
    if n and n < len(idx):
        idx, _ = train_test_split(idx, train_size=n, stratify=train[FAMILY].iloc[idx], random_state=cfg["seed"])
        idx = np.sort(idx)
    regen = np.empty(len(idx), dtype=np.int8)
    for a, (_, te) in enumerate(make_folds(train.iloc[idx].reset_index(drop=True), k, cfg["seed"])):
        regen[te] = a
    same_rows = np.array_equal(rows, idx)
    prev = [float(train[LABEL].to_numpy()[rows[fold == a]].mean()) for a in range(k)]
    res["perfiles"][tag] = {
        "filas": len(rows), "tamaños_fold": np.bincount(fold).tolist(), "prevalencia_por_fold": prev,
        "todas_en_desarrollo": bool(np.isin(rows, dev).all()), "filas_de_validacion": int(np.isin(rows, val).sum()),
        "grupos_compartidos_con_validacion": int(np.intersect1d(hs, h_tr[val]).size),
        "grupos_que_cruzan_folds": int(crossing),
        "muestra_regenerable_con_codigo_actual": bool(same_rows),
        "folds_regenerables_con_codigo_actual": bool(same_rows and np.array_equal(regen, fold)),
        "gemelos_de_la_muestra_fuera_de_ella_en_desarrollo": int(np.isin(h_tr[np.setdiff1d(dev, rows)], hs).sum()),
    }
    r = res["perfiles"][tag]
    C.ok(f"[{tag}] filas ⊂ desarrollo, 0 de validación, 0 grupos compartidos con validación",
         r["todas_en_desarrollo"] and r["filas_de_validacion"] == 0 and r["grupos_compartidos_con_validacion"] == 0)
    C.ok(f"[{tag}] ningún grupo cruza folds", crossing == 0, f"{crossing} grupos cruzan")
    C.ok(f"[{tag}] muestra y folds regenerables con el código y la semilla actuales", r["folds_regenerables_con_codigo_actual"])

# ---------------------------------------------------------------- 5. orden de filas e identificadores
def runs(s) -> int:
    v = pd.Series(s).to_numpy()
    return int((v[1:] != v[:-1]).sum() + 1)

res["orden_de_filas"] = {
    s: {"id_es_1_a_n_en_orden": bool(np.array_equal(d[ID_COL].to_numpy(), np.arange(1, len(d) + 1))),
        "rachas_de_label": runs(d[LABEL]), "rachas_de_attack_cat": runs(d[FAMILY]),
        "primeras_rachas_attack_cat": [(k, int(n)) for k, n in
                                       d.groupby((d[FAMILY] != d[FAMILY].shift()).cumsum())[FAMILY].agg(["first", "size"]).head(12).itertuples(index=False)]}
    for s, d in (("train", train), ("test", test))}
res["metadatos_ausentes"] = {
    "columnas_presentes": list(train.columns),
    "ausentes_para_separar_sesiones_o_capturas": ["srcip", "sport", "dstip", "dsport", "stime", "ltime"],
    "consecuencia": "No se puede agrupar por host, sesión, captura ni ventana temporal. La independencia entre particiones "
                    "más allá de la igualdad exacta de predictores no es verificable con estos archivos.",
}

# ---------------------------------------------------------------- 6. `rate` (no está en el diccionario): relación empírica
d = train[train["dur"] > 0]
approx = (d["spkts"] + d["dpkts"] - 1) / d["dur"]
res["rate_empirico"] = {
    "hipotesis": "rate ≈ (spkts + dpkts − 1) / dur cuando dur > 0 (inferencia empírica; la documentación no lo define)",
    "filas_dur_positiva": len(d),
    "proporcion_con_error_relativo_menor_1e-3": float((np.abs(d["rate"] - approx) <= 1e-3 * np.maximum(approx.abs(), 1e-9)).mean()),
    "rate_cuando_dur_es_0": train.loc[train["dur"] == 0, "rate"].describe().to_dict() if (train["dur"] == 0).any() else "sin filas",
}

# ---------------------------------------------------------------- 7. sttl: procedencia empírica
def por_valor(df):
    g = df.groupby("sttl")[LABEL].agg(["size", "mean"]).sort_values("size", ascending=False).head(8)
    return {int(k): {"n": int(r["size"]), "prop_ataque": round(float(r["mean"]), 4)} for k, r in g.iterrows()}

D, V = train.iloc[dev], train.iloc[val]
rule = D.groupby("sttl")[LABEL].mean().ge(0.5).astype(int)
default = int(D[LABEL].mean() >= 0.5)
def acc(df):
    pred = df["sttl"].map(rule).fillna(default).astype(int)
    return {"accuracy": float((pred == df[LABEL]).mean()),
            "recall_ataque": float(pred[df[LABEL] == 1].mean()), "fpr": float(pred[df[LABEL] == 0].mean())}
res["sttl"] = {
    "valores_mas_frecuentes": {"desarrollo": por_valor(D), "validacion": por_valor(V), "test (descriptivo, posterior)": por_valor(test)},
    "regla_de_una_variable": {
        "definicion": "clase mayoritaria de cada valor de sttl, aprendida SOLO en desarrollo. Diagnóstico, no un modelo candidato.",
        "validacion": acc(V), "test (descriptivo, posterior; no se usa para decidir nada)": acc(test)},
}

# ---------------------------------------------------------------- 8. early stopping del MLP: partición interna
# MLPClassifier(early_stopping=True) aparta validation_fraction=0.1 con train_test_split estratificado por y y SIN grupos.
# Aquí se repite esa misma llamada sobre desarrollo con varias semillas (no es la partición exacta del modelo guardado).
y_dev, h_dev = train[LABEL].to_numpy()[dev], h_tr[dev]
sim = []
for seed in range(5):
    tr_i, va_i = train_test_split(np.arange(len(dev)), test_size=0.1, stratify=y_dev, random_state=seed)
    twin = np.isin(h_dev[va_i], h_dev[tr_i])
    sim.append({"semilla": seed, "filas_validacion_interna": len(va_i), "con_gemelo_exacto_en_entrenamiento_interno": int(twin.sum()),
                "proporcion": float(twin.mean())})
res["mlp_early_stopping_simulado"] = {
    "que_es": "train_test_split(test_size=0.1, stratify=y) sobre las 140,273 filas de desarrollo; proporción de filas de la "
              "validación interna con un duplicado exacto de predictores en el entrenamiento interno",
    "simulaciones": sim, "proporcion_media": float(np.mean([s["proporcion"] for s in sim])),
    "referencia_folds_externos": "0 grupos cruzan (sección 4)",
}
C.ok("MLP: la partición interna de early stopping NO respeta grupos (hallazgo esperado)",
     res["mlp_early_stopping_simulado"]["proporcion_media"] > 0,
     f"{res['mlp_early_stopping_simulado']['proporcion_media']:.1%} de la validación interna tiene gemelo en el entrenamiento interno")

res["comprobaciones"] = C.filas
guardar("01_particiones_y_coincidencias.json", res)
for k in ("coincidencias_train_test", "dev_val", "orden_de_filas", "rate_empirico", "sttl"):
    print(k, res[k])
raise SystemExit(C.salir())
