#!/usr/bin/env python
"""¿Con qué filas y columnas se ajustaron los modelos guardados? Evidencia sobre los artefactos históricos.

    python auditoria_leakage/scripts/02_modelos_congelados.py        (unos 5 minutos; presupuesto explícito abajo)

No ejecuta tune ni freeze y no escribe fuera de auditoria_leakage/. Los reajustes de comprobación se hacen en memoria
y se descartan: no son resultados nuevos.

A. Esquema: cada pipeline guardado espera exactamente los 42 predictores.
B. Estadísticas aprendidas: medianas, medias y varianzas de los preprocesadores guardados frente a las calculadas
   aquí sobre desarrollo, sobre todo el CSV training y sobre training + test.
C. Conteos de filas que el propio estimador conserva (cuando existen).
D. Reajuste de comprobación: el campeón (y tres modelos baratos) reajustados SOLO con desarrollo y con el código
   actual deben reproducir los scores del artefacto guardado. Control: un reajuste con desarrollo + validación NO.
E. Validación cruzada de cuatro configuraciones baratas con los folds guardados frente a las filas históricas.
F. Espacios de búsqueda: el muestreo actual reproduce, en orden, las configuraciones de la tabla histórica.
G. Predecir no modifica el pipeline.
H. Campeón y umbrales recalculados solo con las predicciones de validación.
I. MLP: estado del early stopping.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import time

import joblib
import numpy as np
import pandas as pd

from _comun import ROOT, Chequeos, datos, frozen, guardar, splits
from src.data import CATEGORICAL, FAMILY, FORBIDDEN_IN_X, LABEL, NUMERIC, PREDICTORS
from src.evaluation import choose_threshold
from src.experiments import _cv_row, _decode
from src.models import REGISTRY, build_pipeline, continuous_scores, sample_params
from src.preprocessing import CategoryCaster, log1p_nonneg

C = Chequeos()
cfg, train, test = datos()
dev, val = splits()
fz = frozen()
D, V = train.iloc[dev].reset_index(drop=True), train.iloc[val].reset_index(drop=True)
res: dict = {"modelos": {}}
t_start = time.time()

conjuntos = {"desarrollo": D, "training_completo": train, "training_mas_test": pd.concat([train, test], ignore_index=True)}
ref = {k: {"mediana": d[NUMERIC].median().to_numpy(), "media_log": log1p_nonneg(d[NUMERIC]).mean().to_numpy(),
           "var_log": log1p_nonneg(d[NUMERIC]).var(ddof=0).to_numpy(),
           "cats": {c: sorted(d[c].unique()) for c in CATEGORICAL}, "prev": float(d[LABEL].mean())}
       for k, d in conjuntos.items()}
res["poder_discriminante_de_las_referencias"] = {
    "medianas_que_difieren_dev_vs_training": int((ref["desarrollo"]["mediana"] != ref["training_completo"]["mediana"]).sum()),
    "max_dif_media_log_dev_vs_training": float(np.abs(ref["desarrollo"]["media_log"] - ref["training_completo"]["media_log"]).max()),
    "max_dif_media_log_dev_vs_training_mas_test": float(np.abs(ref["desarrollo"]["media_log"] - ref["training_mas_test"]["media_log"]).max()),
    "categorias_en_training_ausentes_en_dev": {c: sorted(set(ref["training_completo"]["cats"][c]) - set(ref["desarrollo"]["cats"][c])) for c in CATEGORICAL},
    "categorias_en_test_ausentes_en_dev": {c: sorted(set(test[c]) - set(ref["desarrollo"]["cats"][c])) for c in CATEGORICAL},
}

# ---------------------------------------------------------------- A, B, C
items = [(k, v["archivo"], "binario") for k, v in fz["modelos"].items()]
items += [(f"mc_{k}", v["archivo"], "multiclase") for k, v in fz["multiclase"]["modelos"].items()]
pipes = {}
for name, rel, task in items:
    pipe = joblib.load(ROOT / rel)
    pipes[name] = pipe
    info: dict = {"tarea": task}
    # CategoryCaster (HistGB) no registra feature_names_in_: el esquema lo valida el estimador final.
    cols = list(pipe[0].feature_names_in_ if hasattr(pipe[0], "feature_names_in_") else pipe[-1].feature_names_in_)
    info["esquema_registrado_en"] = "preprocesador" if hasattr(pipe[0], "feature_names_in_") else "estimador final"
    info["columnas_de_entrada"] = len(cols)
    C.ok(f"[{name}] entrada == 42 predictores; sin id, label ni attack_cat", cols == PREDICTORS and not FORBIDDEN_IN_X & set(cols))
    prep, clf = pipe[0], pipe[-1]
    if isinstance(prep, CategoryCaster):
        info["categorias == desarrollo"] = prep.categories_ == ref["desarrollo"]["cats"]
        C.ok(f"[{name}] categorías nativas aprendidas == categorías de desarrollo", info["categorias == desarrollo"])
    else:
        num, cat = prep.named_transformers_["num"], prep.named_transformers_["cat"]
        for k in conjuntos:
            info[f"mediana_max_dif_vs_{k}"] = float(np.abs(num["imputar"].statistics_ - ref[k]["mediana"]).max())
        C.ok(f"[{name}] medianas del imputador == desarrollo", info["mediana_max_dif_vs_desarrollo"] == 0)
        if "escalar" in num.named_steps:
            for k in conjuntos:
                info[f"media_max_dif_vs_{k}"] = float(np.abs(num["escalar"].mean_ - ref[k]["media_log"]).max())
                info[f"var_max_dif_vs_{k}"] = float(np.abs(num["escalar"].var_ - ref[k]["var_log"]).max())
            C.ok(f"[{name}] media/varianza del escalador == desarrollo y != training completo ni training+test",
                 info["media_max_dif_vs_desarrollo"] < 1e-9 and info["var_max_dif_vs_desarrollo"] < 1e-9
                 and info["media_max_dif_vs_training_completo"] > 1e-6 and info["media_max_dif_vs_training_mas_test"] > 1e-6,
                 f"dif. media: dev {info['media_max_dif_vs_desarrollo']:.1e}, training {info['media_max_dif_vs_training_completo']:.1e}, "
                 f"training+test {info['media_max_dif_vs_training_mas_test']:.1e}")
        learned = {c: sorted(map(str, k)) for c, k in zip(CATEGORICAL, cat["onehot"].categories_)}
        info["categorias_onehot == desarrollo"] = learned == ref["desarrollo"]["cats"]
        info["categorias_solo_de_test_presentes"] = sorted(set(learned["state"]) & {"ACC", "CLO"})
        C.ok(f"[{name}] categorías one-hot == desarrollo (sin las exclusivas de test)",
             info["categorias_onehot == desarrollo"] and not info["categorias_solo_de_test_presentes"])
    # Conteos de filas que el estimador conserva.
    n = None
    kind = type(clf).__name__
    if kind == "DummyClassifier":
        info["class_prior_ataque"] = float(clf.class_prior_[1])
        C.ok(f"[{name}] prior == prevalencia de desarrollo (!= training completo)",
             abs(clf.class_prior_[1] - ref["desarrollo"]["prev"]) < 1e-15 and abs(clf.class_prior_[1] - ref["training_completo"]["prev"]) > 1e-9)
    elif kind == "GaussianNB":
        n = int(clf.class_count_.sum())
    elif kind == "KNeighborsClassifier":
        n = int(clf.n_samples_fit_)
    elif kind in ("DecisionTreeClassifier",):
        n = int(clf.tree_.n_node_samples[0])
    elif kind in ("ExtraTreesClassifier", "AdaBoostClassifier"):
        n = int(clf.estimators_[0].tree_.n_node_samples[0])
    elif kind == "GradientBoostingClassifier":
        n = int(clf.estimators_[0, 0].tree_.n_node_samples[0])
        info["prior_inicial_ataque"] = float(clf.init_.class_prior_[1])
    elif kind == "SGDClassifier":
        n = int(round((clf.t_ - 1) / clf.n_iter_))
    elif kind == "MLPClassifier":
        info["filas_entrenamiento_interno (t_/n_iter_)"] = int(round(clf.t_ / clf.n_iter_))
        info["esperado_90pct_de_desarrollo"] = len(D) - int(np.ceil(0.1 * len(D)))
        C.ok(f"[{name}] entrenamiento interno == 90 % de desarrollo",
             abs(info["filas_entrenamiento_interno (t_/n_iter_)"] - info["esperado_90pct_de_desarrollo"]) <= 1)
    if n is not None:
        info["filas_de_ajuste_segun_el_estimador"] = n
        C.ok(f"[{name}] el estimador registra {len(D):,} filas de ajuste (desarrollo)", n == len(D), n)
    else:
        info.setdefault("filas_de_ajuste_segun_el_estimador", "el estimador no conserva este dato")
    if task == "multiclase":
        info["clases"] = list(map(str, clf.classes_))
        C.ok(f"[{name}] clases == familias de desarrollo", info["clases"] == sorted(D[FAMILY].unique()))
    res["modelos"][name] = info

# ---------------------------------------------------------------- D. reajuste de comprobación (en memoria)
pv = pd.read_csv(ROOT / "results" / "predictions_val_final.csv.gz")
C.ok("predictions_val_final: mismas filas y etiquetas que la validación de splits.npz",
     np.array_equal(pv["id"].to_numpy(), V["id"].to_numpy()) and np.array_equal(pv[LABEL].to_numpy(), V[LABEL].to_numpy()))
res["reajuste"] = {}
for name in ("gb", "tree", "gnb", "dummy"):
    t0 = time.time()
    again = build_pipeline(name, cfg["seed"], _decode(json.dumps(fz["modelos"][name]["params"])), cfg["onehot_min_frequency"])
    again.fit(D[PREDICTORS], D[LABEL].to_numpy())
    s_new = continuous_scores(again, V[PREDICTORS])[0]
    s_old = continuous_scores(pipes[name], V[PREDICTORS])[0]
    d_model, d_csv = float(np.abs(s_new - s_old).max()), float(np.abs(s_old - pv[f"score_{name}"].to_numpy()).max())
    res["reajuste"][name] = {"segundos": round(time.time() - t0, 1), "max_dif_reajuste_vs_artefacto": d_model,
                             "max_dif_artefacto_vs_csv_de_validacion": d_csv,
                             "umbral_recalculado == congelado": choose_threshold(V[LABEL], s_new) == fz["modelos"][name]["umbral_validacion"]}
    C.ok(f"[{name}] reajustado SOLO con desarrollo reproduce los scores del artefacto en validación",
         d_model < 1e-12 and d_csv < 1e-12 and res["reajuste"][name]["umbral_recalculado == congelado"],
         f"dif. máx. {d_model:.1e}; {res['reajuste'][name]['segundos']} s")
# Control: si el árbol se hubiera ajustado con desarrollo + validación, los scores serían otros.
ctrl = build_pipeline("tree", cfg["seed"], _decode(json.dumps(fz["modelos"]["tree"]["params"])), cfg["onehot_min_frequency"])
ctrl.fit(train[PREDICTORS], train[LABEL].to_numpy())
d_ctrl = float(np.abs(continuous_scores(ctrl, V[PREDICTORS])[0] - continuous_scores(pipes["tree"], V[PREDICTORS])[0]).max())
res["reajuste"]["control_tree_con_training_completo"] = {"max_dif_vs_artefacto": d_ctrl}
C.ok("Control: árbol reajustado con desarrollo + validación NO reproduce el artefacto (la prueba discrimina)", d_ctrl > 1e-3, f"dif. máx. {d_ctrl:.3f}")

# ---------------------------------------------------------------- E. CV con los folds guardados
f = np.load(ROOT / "artifacts" / "folds_final_5f.npz")
assert np.array_equal(f["train_row"], dev)
folds = [(np.flatnonzero(f["fold"] != k), np.flatnonzero(f["fold"] == k)) for k in range(5)]
search = pd.read_csv(ROOT / "results" / "search_binary_final.csv")
late = pd.to_datetime(search["timestamp"]) > pd.Timestamp(fz["congelado"])
orig = search[~late]
res["cv_reproducida"] = {}
for name in ("dummy", "gnb", "tree", "logreg"):
    row = orig.loc[orig[orig["model"] == name]["mean_ap"].idxmax()]
    t0 = time.time()
    got = _cv_row(build_pipeline(name, cfg["seed"], _decode(row["params"]), cfg["onehot_min_frequency"]),
                  D[PREDICTORS], D[LABEL], folds, "binary", cfg["n_jobs"])
    dif = max(abs(got[k] - row[k]) for k in ("mean_ap", "std_ap", "mean_roc_auc", "mean_f1_macro", "mean_especificidad"))
    res["cv_reproducida"][name] = {"params": row["params"], "mean_ap_historico": float(row["mean_ap"]), "mean_ap_ahora": float(got["mean_ap"]),
                                   "max_dif_en_5_metricas": float(dif), "segundos": round(time.time() - t0, 1)}
    C.ok(f"[{name}] CV con los folds guardados reproduce la fila histórica", dif < 1e-9, f"AP {got['mean_ap']:.6f}; dif. máx. {dif:.1e}")

# ---------------------------------------------------------------- F. espacios de búsqueda
p = cfg["profiles"]["final"]
res["espacios"] = {}
for name in p["models"]:
    n = p.get("overrides", {}).get(name, {}).get("n_configs", p["n_configs"])
    plan = [json.dumps(c, sort_keys=True) for c in sample_params(name, n, cfg["seed"])]
    hist = list(orig[orig["model"] == name]["params"])
    okp = hist == plan[: len(hist)]
    res["espacios"][name] = {"planificadas_ahora": len(plan), "en_tabla_historica": len(hist), "mismo_orden_y_valores": okp}
    C.ok(f"[{name}] el muestreo actual reproduce las {len(hist)} configuraciones históricas, en orden", okp)
res["fila_posterior"] = {"filas": int(late.sum()), "detalle": search[late][["model", "params", "mean_ap", "timestamp"]].to_dict("records"),
                         "estaba_en_el_plan_original_de_knn": bool(search[late]["params"].isin(
                             [json.dumps(c, sort_keys=True) for c in sample_params("knn", 4, cfg["seed"])]).all()),
                         "cambiaria_la_mejor_config_de_knn": bool(search[search["model"] == "knn"]["mean_ap"].idxmax() in search[late].index)}

# ---------------------------------------------------------------- G. predecir no modifica el pipeline
def digest(o) -> str:
    return hashlib.sha256(pickle.dumps(o)).hexdigest()

novel = pd.concat([V[PREDICTORS].head(2000), test[PREDICTORS].head(2000)], ignore_index=True)
for name, pipe in pipes.items():
    X = novel.head(300) if "knn" in name else novel
    before = digest(pipe)
    pipe.predict(X)
    (pipe.predict_proba if hasattr(pipe[-1], "predict_proba") else pipe.decision_function)(X)
    C.ok(f"[{name}] predecir sobre validación y test no cambia el pipeline (pickle idéntico)", digest(pipe) == before)

# ---------------------------------------------------------------- H. campeón y umbrales solo con validación
cands = {k: v for k, v in fz["modelos"].items() if k != "dummy" and REGISTRY[k].core}
from sklearn.metrics import average_precision_score
ap = {k: float(average_precision_score(pv[LABEL], pv[f"score_{k}"])) for k in fz["modelos"]}
top = max(ap[k] for k in cands)
tied = [k for k in cands if top - ap[k] <= cfg["tie_tolerance_ap"]]
champ = min(tied, key=lambda k: (cands[k]["tier"], cands[k]["predict_ms_por_1000"], cands[k]["size_mb"]))
thr_bad = [k for k, v in fz["modelos"].items()
           if np.float32(choose_threshold(pv[LABEL], pv[f"score_{k}"])) != np.float32(v["umbral_validacion"])]
res["seleccion"] = {"ap_validacion_recalculado": ap, "empatados": tied, "campeon": champ, "umbrales_distintos": thr_bad,
                    "entradas_usadas": "results/predictions_val_final.csv.gz + latencia y tamaño de frozen.json; ningún dato de test"}
C.ok("Campeón recalculado solo con validación == frozen.json", champ == fz["campeon"] and sorted(tied) == sorted(fz["empatados_en_validacion"]))
C.ok("Umbrales recalculados solo con validación == frozen.json (15 modelos)", not thr_bad, thr_bad)

# ---------------------------------------------------------------- I. MLP
mlp = pipes["mlp"][-1]
acc_val_ext = float(((pv["score_mlp"] >= 0.5).astype(int) == pv[LABEL]).mean())
res["mlp"] = {"early_stopping": mlp.early_stopping, "validation_fraction": mlp.validation_fraction, "n_iter_": int(mlp.n_iter_),
              "max_iter": mlp.max_iter, "n_iter_no_change": mlp.n_iter_no_change,
              "accuracy_validacion_interna_por_epoca": [round(float(x), 5) for x in mlp.validation_scores_],
              "mejor_accuracy_validacion_interna (con gemelos en el entrenamiento interno)": float(mlp.best_validation_score_),
              "accuracy_validacion_de_decision_externa_agrupada_umbral_0.5": acc_val_ext}

res["segundos_totales"] = round(time.time() - t_start, 1)
res["comprobaciones"] = C.filas
guardar("02_modelos_congelados.json", res)
print(json.dumps({k: res[k] for k in ("poder_discriminante_de_las_referencias", "reajuste", "cv_reproducida", "fila_posterior", "mlp")},
                 indent=1, ensure_ascii=False, default=str)[:5000])
raise SystemExit(C.salir())
