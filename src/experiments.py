"""Búsquedas con folds comunes, ablaciones, congelación del protocolo y evaluación final."""
from __future__ import annotations

import hashlib
import json
import pickle
import platform
import time
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, f1_score, make_scorer, recall_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from .data import (CATEGORICAL, FAMILY, ID_COL, LABEL, NUMERIC, PREDICTORS, ROOT, dev_data, get_splits,
                   load_split, log, partition_hash, predictor_hash, raw_path, sha256, write_json)
from .evaluation import binary_metrics, choose_threshold, multiclass_metrics, paired_bootstrap
from .models import REGISTRY, build_pipeline, continuous_scores, sample_params, standard_threshold
from .preprocessing import TopKColumns

RESULTS = ROOT / "results"
SCORING = {
    "binary": {"ap": "average_precision", "roc_auc": "roc_auc", "f1_macro": "f1_macro",
               "recall_ataque": "recall", "especificidad": make_scorer(recall_score, pos_label=0)},
    "multiclass": {"f1_macro": "f1_macro", "f1_weighted": "f1_weighted", "accuracy": "accuracy"},
}
MAIN_METRIC = {"binary": "ap", "multiclass": "f1_macro"}


def artifacts_dir(profile: str):
    path = ROOT / "artifacts" / profile
    (path / "models").mkdir(parents=True, exist_ok=True)
    return path


def search_path(task: str, profile: str, out_dir=None):
    return (out_dir or RESULTS) / f"search_{task}_{profile}.csv"


def require_unfrozen(profile: str) -> None:
    """Una ejecución congelada es inmutable: ni búsquedas ni congelaciones nuevas escriben sobre ella.

    Excepción: «smoke», que solo verifica el funcionamiento y nunca produce resultados finales.
    """
    path = ROOT / "artifacts" / profile / "frozen.json"
    if profile != "smoke" and path.exists():
        raise RuntimeError(
            f"Ya existe una ejecución congelada en {path.relative_to(ROOT)}; no se sobrescribe ni se le añaden "
            f"resultados. Para una ejecución nueva usa otro identificador, por ejemplo `--run-id rev1` "
            f"(escribirá en artifacts/{profile}-rev1/ y en results/*_{profile}-rev1.*).")


# Código del que dependen los resultados de una búsqueda; su huella entra en la clave de caché.
CODE_FILES = ("data.py", "preprocessing.py", "models.py")


def run_context(cfg: dict, profile: str, task: str, df: pd.DataFrame, folds) -> dict:
    """Huella de todo lo que determina un resultado de CV: datos, configuración, particiones y código."""
    import sklearn
    code = hashlib.sha256(b"".join((ROOT / "src" / f).read_bytes() for f in CODE_FILES)).hexdigest()
    ctx = {"tarea": task, "perfil": profile,
           "datos_train_sha256": sha256(raw_path(cfg, "train")),
           "config": {"seed": cfg["seed"], "validation_fraction": cfg["validation_fraction"],
                      "onehot_min_frequency": cfg["onehot_min_frequency"],
                      "sample_rows": cfg["profiles"][profile].get("sample_rows"), "n_rows": len(df),
                      "n_folds": len(folds)},
           "particiones_sha256": partition_hash(df, folds),
           "codigo": {"archivos": [f"src/{f}" for f in CODE_FILES], "sha256": code},
           "scikit-learn": sklearn.__version__}
    ctx["id"] = hashlib.sha256(json.dumps(ctx, sort_keys=True).encode()).hexdigest()[:16]
    return ctx


def _decode(params_json: str) -> dict:
    return {k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(params_json).items()}


def _append(path, row: dict) -> None:
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def _cv_row(pipe, X, y, folds, task, n_jobs) -> dict:
    """Valida un pipeline con los folds comunes; devuelve medias y desviaciones entre folds."""
    try:
        cv = cross_validate(pipe, X, y, cv=folds, scoring=SCORING[task], n_jobs=n_jobs, error_score="raise")
    except Exception as exc:  # se registra el fallo; nunca se inventa una puntuación
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:300]}
    row = {"status": "ok", "error": ""}
    for m in SCORING[task]:
        row[f"mean_{m}"], row[f"std_{m}"] = cv[f"test_{m}"].mean(), cv[f"test_{m}"].std()
    row["fit_s_mean"], row["score_s_mean"] = cv["fit_time"].mean(), cv["score_time"].mean()
    return row


def run_search(cfg: dict, profile: str, task: str = "binary", only: list[str] | None = None,
               out_dir=None) -> None:
    """Búsqueda aleatoria por modelo. Persiste cada configuración: se puede interrumpir y reanudar.

    `out_dir` redirige todas las salidas (tabla, estado, contexto y folds) fuera de results/ y artifacts/.
    """
    if out_dir is None:
        require_unfrozen(profile)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
    rdir = out_dir or RESULTS
    p = cfg["profiles"][profile]
    models = p["models"] if task == "binary" else p.get("multiclass_models", [])
    models = [m for m in models if not only or m in only]
    if not models:
        return
    n_folds = p["folds"] if task == "binary" else p.get("multiclass_folds", p["folds"])
    df, folds = dev_data(cfg, profile, n_folds, out_dir)
    X, y = df[PREDICTORS], df[LABEL] if task == "binary" else df[FAMILY]
    out = search_path(task, profile, out_dir)
    ctx = run_context(cfg, profile, task, df, folds)
    done = set()
    if out.exists():
        prev = pd.read_csv(out)
        # Solo se reanuda sobre filas del mismo contexto. Las tablas anteriores a esta huella no la llevan
        # y no se les atribuye: se conservan intactas y la ejecución nueva va a otro identificador.
        if "contexto" not in prev.columns or set(prev["contexto"]) != {ctx["id"]}:
            raise RuntimeError(
                f"{out.name} contiene resultados de otro contexto (datos, configuración, particiones o código "
                "distintos, o anteriores al registro de contexto). No se mezclan: usa `--run-id <nombre>` para "
                "una ejecución nueva o mueve ese archivo a otra carpeta.")
        done = set(prev["key"])
    write_json(rdir / f"search_{task}_{profile}_contexto.json", ctx)
    status_path = rdir / f"search_{task}_{profile}_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    n_default = p["n_configs"] if task == "binary" else p.get("multiclass_n_configs", p["n_configs"])
    log.info("Búsqueda %s/%s: %d filas, %d folds, modelos=%s", task, profile, len(df), n_folds, models)
    for name in models:
        if name not in REGISTRY:
            status[name] = {"estado": "skipped", "motivo": "dependencia opcional no instalada"}
            log.warning("%s omitido: no disponible en este entorno", name)
            continue
        over = p.get("overrides", {}).get(name, {}) if task == "binary" else {}
        cands = sample_params(name, over.get("n_configs", n_default), cfg["seed"])
        budget = 60 * over.get("budget_min", p["budget_min_per_model"])
        t0, ran, state = time.time(), 0, "completo"
        for params in cands:
            pj = json.dumps(params, sort_keys=True)
            key = hashlib.sha1(json.dumps([ctx["id"], name, pj]).encode()).hexdigest()[:16]
            if key in done:
                continue
            if time.time() - t0 > budget:  # límite blando: se comprueba entre configuraciones
                state = "truncado_por_presupuesto"
                log.warning("%s: presupuesto agotado; quedan configuraciones sin evaluar", name)
                break
            pipe = build_pipeline(name, cfg["seed"], params, cfg["onehot_min_frequency"])
            row = _cv_row(pipe, X, y, folds, task, cfg["n_jobs"])
            row = {"task": task, "profile": profile, "model": name, "params": pj, "key": key,
                   "contexto": ctx["id"], "n_rows": len(df), "n_folds": n_folds, **row,
                   "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            _append(out, row)
            done.add(key)
            ran += 1
            main = row.get(f"mean_{MAIN_METRIC[task]}", float("nan"))
            log.info("%s %s -> %s=%.4f (%.1fs/fold) %s", name, pj, MAIN_METRIC[task], main,
                     row.get("fit_s_mean", float("nan")), row["error"])
        status[name] = {"estado": state, "planificadas": len(cands), "ejecutadas_ahora": ran,
                        "segundos_ahora": round(time.time() - t0, 1)}
        write_json(status_path, status)


def best_configs(task: str, profile: str) -> pd.DataFrame:
    """Mejor configuración por modelo según la métrica principal de CV (empate: la primera evaluada)."""
    path = search_path(task, profile)
    if not path.exists():
        raise FileNotFoundError(f"No existe {path.name}: ejecuta antes la búsqueda del perfil «{profile}».")
    df = pd.read_csv(path)
    df = df[df["status"] == "ok"]
    metric = f"mean_{MAIN_METRIC[task]}"
    best = df.loc[df.groupby("model", sort=False)[metric].idxmax()]
    return best.sort_values(metric, ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------- ablaciones

def run_ablations(cfg: dict, profile: str) -> None:
    """Desbalance (dos mejores modelos) y selección de variables (el mejor), con los mismos folds."""
    from imblearn.over_sampling import RandomOverSampler   # solo esta etapa necesita imbalanced-learn
    from imblearn.pipeline import Pipeline as ImbPipeline
    require_unfrozen(profile)
    best = best_configs("binary", profile)
    best = best[best["model"] != "dummy"]
    df, folds = dev_data(cfg, profile)
    X, y = df[PREDICTORS], df[LABEL]
    seed, mf = cfg["seed"], cfg["onehot_min_frequency"]

    out = RESULTS / f"imbalance_{profile}.csv"
    if out.exists():
        log.info("%s ya existe; se conserva (bórralo para repetir).", out.name)
    else:
        for _, r in best.head(2).iterrows():
            name, params = r["model"], _decode(r["params"])
            has_cw = REGISTRY[name].class_weight
            base = {**params, **({"class_weight": None} if has_cw else {})}
            variants = {"sin_correccion": build_pipeline(name, seed, base, mf)}
            if has_cw:
                variants["pesos_de_clase"] = build_pipeline(name, seed, {**params, "class_weight": "balanced"}, mf)
            plain = build_pipeline(name, seed, base, mf)
            # El remuestreo vive dentro del pipeline de imblearn: solo toca el entrenamiento de cada fold.
            variants["random_oversampler"] = ImbPipeline(
                [("ros", RandomOverSampler(random_state=seed)), *plain.steps])
            for vname, pipe in variants.items():
                row = _cv_row(pipe, X, y, folds, "binary", cfg["n_jobs"])
                _append(out, {"model": name, "variante": vname, "n_rows": len(df), "n_folds": len(folds), **row})
                log.info("desbalance %s/%s -> AP=%.4f", name, vname, row.get("mean_ap", float("nan")))

    out = RESULTS / f"selection_{profile}.csv"
    if out.exists():
        log.info("%s ya existe; se conserva.", out.name)
        return
    r = best.iloc[0]
    name, params = r["model"], _decode(r["params"])
    full = build_pipeline(name, seed, params, mf)
    for vname, pipe in {"completo_42": full,
                        "reducido_top20": Pipeline([("sel", TopKColumns(k=20, random_state=seed)),
                                                    *build_pipeline(name, seed, params, mf).steps])}.items():
        row = _cv_row(pipe, X, y, folds, "binary", cfg["n_jobs"])
        t0 = time.time()
        pipe.fit(X, y)
        row.update(fit_s_completo=time.time() - t0, size_mb=len(pickle.dumps(pipe)) / 1e6,
                   columnas=json.dumps(pipe[0].columns_) if vname != "completo_42" else "todas")
        t0 = time.time()
        continuous_scores(pipe, X)
        row["predict_ms_por_1000"] = 1e6 * (time.time() - t0) / len(X)
        _append(out, {"model": name, "variante": vname, "n_rows": len(df), "n_folds": len(folds), **row})
        log.info("selección %s/%s -> AP=%.4f", name, vname, row.get("mean_ap", float("nan")))


# ----------------------------------------------------------------------------- congelación

def _fit_timed(pipe, X, y) -> tuple[float, list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.time()
        pipe.fit(X, y)
        seconds = time.time() - t0
    return seconds, sorted({f"{w.category.__name__}: {str(w.message)[:160]}" for w in caught})


def _versions() -> dict:
    import sklearn
    try:
        import imblearn
        imb = imblearn.__version__
    except ImportError:
        imb = "no instalado"
    return {"python": platform.python_version(), "plataforma": platform.platform(),
            "procesador": platform.processor() or platform.machine(), "scikit-learn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "imbalanced-learn": imb,
            "joblib": joblib.__version__}


def freeze(cfg: dict, profile: str) -> dict:
    """Entrena las configuraciones elegidas en desarrollo; elige campeón y umbrales en validación.

    No lee el CSV de test. El resultado (frozen.json) fija lo que `evaluate` puede evaluar.
    """
    require_unfrozen(profile)   # por defecto no se sobrescribe una ejecución congelada (ver --run-id)
    adir = artifacts_dir(profile)
    ctx_path = RESULTS / f"search_binary_{profile}_contexto.json"
    train = load_split(cfg, "train")
    val = train.iloc[get_splits(cfg, train)["val"]].reset_index(drop=True)
    dev, _ = dev_data(cfg, profile)
    Xd, Xv, yd, yv = dev[PREDICTORS], val[PREDICTORS], dev[LABEL].to_numpy(), val[LABEL].to_numpy()
    seed, mf = cfg["seed"], cfg["onehot_min_frequency"]

    models, val_scores = {}, {ID_COL: val[ID_COL].to_numpy(), LABEL: yv, FAMILY: val[FAMILY].to_numpy()}
    for _, r in best_configs("binary", profile).iterrows():
        name, params = r["model"], _decode(r["params"])
        pipe = build_pipeline(name, seed, params, mf)
        fit_s, warns = _fit_timed(pipe, Xd, yd)
        path = adir / "models" / f"{name}.joblib"
        joblib.dump(pipe, path, compress=3)
        t0 = time.time()
        score, kind = continuous_scores(pipe, Xv)
        pred_s = time.time() - t0
        thr = choose_threshold(yv, score)
        m_val = binary_metrics(yv, score, thr)
        val_scores[f"score_{name}"] = score
        models[name] = {
            "etiqueta": REGISTRY[name].label, "params": params, "tier": REGISTRY[name].tier,
            "cv_ap_media": r["mean_ap"], "cv_ap_desv": r["std_ap"], "tipo_score": kind,
            "umbral_estandar": standard_threshold(kind), "umbral_validacion": thr,
            "val_ap": m_val["average_precision"], "val_f1_ataque": m_val["f1_ataque"], "val_fpr": m_val["fpr"],
            "fit_s": round(fit_s, 2), "predict_ms_por_1000": round(1e6 * pred_s / len(Xv), 3),
            "lote_prediccion": len(Xv),
            "rango_score_validacion": [float(np.quantile(score, 0.001)), float(np.quantile(score, 0.999))], "size_mb": round(path.stat().st_size / 1e6, 3),
            "avisos_ajuste": warns, "archivo": str(path.relative_to(ROOT)), "sha256": sha256(path),
        }
        if warns:
            log.warning("%s: avisos durante el ajuste: %s", name, warns)
        log.info("congelado %s: AP val=%.4f umbral=%.4g (%s) %.1fs %.2fMB", name, m_val["average_precision"],
                 thr, kind, fit_s, models[name]["size_mb"])
    pd.DataFrame(val_scores).to_csv(RESULTS / f"predictions_val_{profile}.csv.gz", index=False)

    # Campeón: mayor AP en validación; ante empate práctico, modelo más simple, rápido y pequeño.
    # Solo compiten los modelos del núcleo (scikit-learn); las extensiones se reportan pero no se despliegan.
    cands = {k: v for k, v in models.items() if k != "dummy" and REGISTRY[k].core}
    top = max(v["val_ap"] for v in cands.values())
    tied = [k for k, v in cands.items() if top - v["val_ap"] <= cfg["tie_tolerance_ap"]]
    champion = min(tied, key=lambda k: (cands[k]["tier"], cands[k]["predict_ms_por_1000"], cands[k]["size_mb"]))
    champ_pipe = joblib.load(ROOT / models[champion]["archivo"])
    joblib.dump(champ_pipe, adir / "champion.joblib", compress=3)

    # Importancia por permutación en validación, por variable original (agrupa sus one-hot).
    pi = permutation_importance(champ_pipe, Xv, yv, scoring="average_precision",
                                n_repeats=cfg["permutation_repeats"], random_state=seed, n_jobs=cfg["n_jobs"])
    (pd.DataFrame({"variable": PREDICTORS, "caida_ap_media": pi.importances_mean, "caida_ap_desv": pi.importances_std})
     .sort_values("caida_ap_media", ascending=False)
     .to_csv(RESULTS / f"permutation_importance_{profile}.csv", index=False))

    normal = dev[dev[LABEL] == 0]
    frozen = {
        "perfil": profile, "es_resultado_final": profile == "final",
        "congelado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "recongelado_tras_evaluar_test": False,   # ya no es posible: una ejecución congelada no se sobrescribe
        "existia_evaluacion_en_test_al_congelar": (RESULTS / "evaluation_log.json").exists(),
        "contexto_busqueda": json.loads(ctx_path.read_text(encoding="utf-8")) if ctx_path.exists() else None,
        "semilla": cfg["seed"], "n_desarrollo": len(dev), "n_validacion": len(val),
        "prevalencia_ataque_desarrollo": float(yd.mean()), "prevalencia_ataque_validacion": float(yv.mean()),
        "campeon": champion, "empatados_en_validacion": tied,
        "regla_campeon": f"entre los modelos del núcleo (scikit-learn), mayor AP en validación; empate si diferencia <= {cfg['tie_tolerance_ap']}: "
                         "menor nivel de complejidad, luego menor latencia, luego menor tamaño",
        "regla_umbral": "máximo F1 de ataque en validación; desempate por menor FPR y luego mayor umbral",
        "politica_metricas": "accuracy, precision/recall/F1 de ataque, F1 macro y weighted, ROC-AUC, AP, FPR, "
                             "especificidad; umbral estándar y umbral de validación",
        "predictores": PREDICTORS, "categoricas": CATEGORICAL, "numericas": NUMERIC,
        "clases": {"0": "normal", "1": "ataque"},
        # Referencia para la explicación local de la app: valores típicos del tráfico normal de desarrollo.
        "referencia_normal": {**normal[NUMERIC].median().to_dict(),
                              **{c: normal[c].mode().iloc[0] for c in CATEGORICAL}},
        "categorias_vistas": {c: sorted(dev[c].unique()) for c in CATEGORICAL},
        "sha256_train_csv": sha256(ROOT / cfg["data"]["raw_dir"] / cfg["data"]["train_file"]),
        "versiones": _versions(), "config": cfg, "modelos": models,
        "campeon_archivo": str((adir / "champion.joblib").relative_to(ROOT)),
        "campeon_sha256": sha256(adir / "champion.joblib"),
    }
    frozen["multiclase"] = _freeze_multiclass(cfg, profile, dev, val, adir)
    write_json(adir / "frozen.json", frozen)
    log.info("Protocolo congelado en %s. Campeón: %s (empatados: %s)", adir / "frozen.json", champion, tied)
    return frozen


def _freeze_multiclass(cfg, profile, dev, val, adir) -> dict | None:
    if not search_path("multiclass", profile).exists():
        return None
    classes = sorted(dev[FAMILY].unique())
    out = {"clases": classes, "modelos": {}}
    for _, r in best_configs("multiclass", profile).iterrows():
        name, params = r["model"], _decode(r["params"])
        pipe = build_pipeline(name, cfg["seed"], params, cfg["onehot_min_frequency"])
        fit_s, warns = _fit_timed(pipe, dev[PREDICTORS], dev[FAMILY])
        path = adir / "models" / f"mc_{name}.joblib"
        joblib.dump(pipe, path, compress=3)
        f1 = f1_score(val[FAMILY], pipe.predict(val[PREDICTORS]), average="macro")
        out["modelos"][name] = {"etiqueta": REGISTRY[name].label, "params": params,
                                "cv_f1_macro_media": r["mean_f1_macro"], "cv_f1_macro_desv": r["std_f1_macro"],
                                "val_f1_macro": float(f1), "fit_s": round(fit_s, 2), "avisos_ajuste": warns,
                                "size_mb": round(path.stat().st_size / 1e6, 3),
                                "archivo": str(path.relative_to(ROOT)), "sha256": sha256(path)}
        log.info("multiclase %s: F1 macro val=%.4f", name, f1)
    out["campeon"] = max(out["modelos"], key=lambda k: out["modelos"][k]["val_f1_macro"])
    return out


# ----------------------------------------------------------------------------- evaluación final

def evaluate(cfg: dict, profile: str = "final") -> None:
    """Evalúa en test las configuraciones congeladas. No ajusta ni selecciona nada."""
    adir = artifacts_dir(profile)
    if not (adir / "frozen.json").exists():
        raise FileNotFoundError("No hay protocolo congelado: ejecuta antes `--stage freeze`.")
    frozen = json.loads((adir / "frozen.json").read_text(encoding="utf-8"))
    if not frozen["es_resultado_final"]:
        raise RuntimeError(f"El perfil «{profile}» no es final: no se evalúa en test.")
    log_path = RESULTS / "evaluation_log.json"
    history = json.loads(log_path.read_text()) if log_path.exists() else []
    if history:
        log.warning("Ya hay %d evaluación(es) previa(s) en test. Repetir es válido solo para reproducir, "
                    "no para seleccionar.", len(history))

    train = load_split(cfg, "train")
    test = load_split(cfg, "test")
    val = train.iloc[get_splits(cfg, train)["val"]]
    dev, _ = dev_data(cfg, profile)
    overlap = np.isin(predictor_hash(test), predictor_hash(train))
    sets = {"ajuste_resustitucion": dev, "validacion": val, "test": test, "test_sin_coincidencias": test[~overlap]}
    yt = test[LABEL].to_numpy()

    rows, fam_rows = [], []
    preds = {ID_COL: test[ID_COL].to_numpy(), LABEL: yt, FAMILY: test[FAMILY].to_numpy(),
             "coincide_con_train": overlap}
    for name, info in frozen["modelos"].items():
        path = ROOT / info["archivo"]
        if sha256(path) != info["sha256"]:
            raise RuntimeError(f"{path.name} no coincide con el hash congelado: vuelve a congelar antes de evaluar.")
        pipe = joblib.load(path)
        score_test, _ = continuous_scores(pipe, test[PREDICTORS])
        preds[f"score_{name}"] = score_test
        for split, df in sets.items():
            score = (score_test if split == "test" else score_test[~overlap] if split == "test_sin_coincidencias"
                     else continuous_scores(pipe, df[PREDICTORS])[0])
            for kind in ("estandar", "validacion"):
                rows.append({"modelo": name, "etiqueta": info["etiqueta"], "split": split, "umbral_tipo": kind,
                             "tipo_score": info["tipo_score"],
                             **binary_metrics(df[LABEL], score, info[f"umbral_{kind}"])})
        hit = score_test >= info["umbral_validacion"]
        for fam, idx in test.groupby(FAMILY).indices.items():
            fam_rows.append({"modelo": name, "familia": fam, "soporte": len(idx),
                             # Para «Normal» la tasa de acierto es la especificidad.
                             "tasa_deteccion": float(hit[idx].mean() if fam != "Normal" else 1 - hit[idx].mean())})
        log.info("evaluado %s", name)
    pd.DataFrame(rows).to_csv(RESULTS / "metrics_final.csv", index=False)
    pd.DataFrame(fam_rows).to_csv(RESULTS / "family_detection_test.csv", index=False)
    pd.DataFrame(preds).to_csv(RESULTS / "predictions_test.csv.gz", index=False)

    # Bootstrap pareado (sin refit): campeón frente al mejor del resto por AP de validación.
    champ = frozen["campeon"]
    others = sorted((k for k in frozen["modelos"] if k not in (champ, "dummy")),
                    key=lambda k: -frozen["modelos"][k]["val_ap"])
    boot = None
    if others:
        boot = {"a": champ, "b": others[0], "metrica": "average_precision", "supuesto": "filas independientes",
                **paired_bootstrap(yt, preds[f"score_{champ}"], preds[f"score_{others[0]}"],
                                   average_precision_score, cfg["bootstrap_resamples"], cfg["seed"])}
    write_json(RESULTS / "bootstrap_test.json", boot)

    mc = frozen.get("multiclase")
    if mc:
        res = {}
        for name, info in mc["modelos"].items():
            pipe = joblib.load(ROOT / info["archivo"])
            classes = list(pipe[-1].classes_)
            for split, df in (("validacion", val), ("test", test)):
                proba = pipe.predict_proba(df[PREDICTORS])
                pred = np.asarray(classes)[proba.argmax(1)]
                res.setdefault(name, {})[split] = multiclass_metrics(df[FAMILY].to_numpy(), pred, classes, proba)
        write_json(RESULTS / "metrics_multiclass.json", {"campeon": mc["campeon"], "modelos": res})

    build_demo_data(cfg, test, overlap)
    history.append({"fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "frozen_sha256": sha256(adir / "frozen.json"), "evaluaciones_previas": len(history),
                    "recongelado_tras_evaluar_test": frozen["recongelado_tras_evaluar_test"]})
    write_json(log_path, history)
    log.info("Evaluación final escrita en results/metrics_final.csv")


def build_demo_data(cfg: dict, test: pd.DataFrame, overlap: np.ndarray) -> None:
    """Registros de demo tomados de test (nunca de entrenamiento), elegidos con semilla."""
    rng = np.random.default_rng(cfg["seed"])
    pool = test[~overlap]  # sin coincidencias con train: el modelo no ha visto estos predictores
    n_rep, n_sc = cfg["demo"]["representative_rows"], cfg["demo"]["scenario_rows"]

    def take(mask, n):
        idx = np.flatnonzero(mask.to_numpy())
        return pool.iloc[rng.choice(idx, size=min(n, len(idx)), replace=False)]

    rep = pool.sample(n=n_rep, random_state=cfg["seed"])  # mezcla aleatoria con la prevalencia del pool
    normal = pool[FAMILY] == "Normal"

    def burst(families, name):  # tráfico normal, bloque dirigido de ataques, vuelta a la normalidad
        third = n_sc // 3
        atk = take(pool[FAMILY].isin(families), third)
        return pd.concat([take(normal, third), atk, take(normal, third)]).assign(escenario=name)

    hard = take(pool[FAMILY].isin(["Fuzzers", "Analysis", "Backdoor", "Shellcode", "Worms"]), n_sc // 2)
    mixed = pd.concat([hard, take(normal, n_sc // 2)]).sample(frac=1, random_state=cfg["seed"])
    demo = pd.concat([rep.assign(escenario="representativo"), burst(["DoS"], "rafaga_dos"),
                      burst(["Reconnaissance"], "reconocimiento"), mixed.assign(escenario="familias_dificiles")])
    demo = demo.rename(columns={ID_COL: "id_test"})
    demo.insert(0, "orden", demo.groupby("escenario").cumcount())
    out = ROOT / "data" / "demo" / "demo_records.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    demo.to_csv(out, index=False)
    write_json(out.with_suffix(".json"), {
        "origen": "Partición oficial de test de UNSW-NB15 (Moustafa y Slay, 2015), filas sin coincidencia "
                  "de predictores con training.",
        "semilla": cfg["seed"], "filas": len(demo), "sha256": sha256(out),
        "escenarios": {
            "representativo": "Muestra aleatoria; conserva la mezcla de clases del conjunto de origen. "
                              "El orden es aleatorio, no cronológico.",
            "rafaga_dos": "PEDAGÓGICO: orden y mezcla alterados a propósito (normal, bloque de DoS, normal).",
            "reconocimiento": "PEDAGÓGICO: normal, bloque de Reconnaissance, normal.",
            "familias_dificiles": "PEDAGÓGICO: mitad normal y mitad familias minoritarias, barajadas.",
        }})
    log.info("Datos de demo: %d filas en %s", len(demo), out.relative_to(ROOT))


# ----------------------------------------------------------------------------- sensibilidad a coincidencias

SENS_CUTS = {
    "test_oficial": "Prueba oficial completa",
    "sin_exactas": "Sin coincidencias exactas de predictores",
    "sin_exactas_ni_aproximadas": "Sin coincidencias exactas ni aproximadas",
    "solo_exactas": "Solo coincidencias exactas",
    "solo_aproximadas": "Solo coincidencias aproximadas (sin las exactas)",
}


def sensitivity_cuts(exact, approx) -> dict[str, np.ndarray]:
    """Cortes de la partición de prueba. solo_exactas + solo_aproximadas + sin_exactas_ni_aproximadas = oficial."""
    exact, approx = np.asarray(exact, dtype=bool), np.asarray(approx, dtype=bool)
    if (exact & ~approx).any():
        raise ValueError("Hay coincidencias exactas que no son aproximadas: el criterio aproximado está mal construido.")
    return {"test_oficial": np.ones_like(exact), "sin_exactas": ~exact, "sin_exactas_ni_aproximadas": ~approx,
            "solo_exactas": exact, "solo_aproximadas": approx & ~exact}


def align_predictions(test: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """Une cada predicción guardada con su fila del CSV de prueba por `id`, sin depender del orden de las filas."""
    for name, df in (("el CSV de prueba", test), ("las predicciones guardadas", preds)):
        if df[ID_COL].duplicated().any():
            raise ValueError(f"Hay `id` repetidos en {name}: no se puede unir fila a fila.")
    if set(test[ID_COL]) != set(preds[ID_COL]):
        raise ValueError("Los `id` de las predicciones guardadas no son los del CSV de prueba.")
    m = test[[ID_COL, LABEL]].merge(preds, on=ID_COL, how="left", suffixes=("", "_guardada"), validate="one_to_one")
    if (m[LABEL] != m[f"{LABEL}_guardada"]).any():
        raise ValueError("La etiqueta guardada no coincide con la del CSV de prueba para algún `id`.")
    return m


def run_sensitivity(cfg: dict) -> pd.DataFrame:
    """Métricas en test con y sin las filas cuyos predictores coinciden con el CSV de entrenamiento.

    Solo lee: predicciones históricas de `evaluate`, umbrales congelados y los dos CSV oficiales. No carga ni ajusta
    modelos, no vuelve a evaluar y no decide nada: es un análisis descriptivo posterior a la evaluación única.
    """
    from sklearn.model_selection import train_test_split

    from .data import approx_predictor_hash
    fpath, ppath, mpath = (ROOT / "artifacts" / "final" / "frozen.json", RESULTS / "predictions_test.csv.gz",
                           RESULTS / "metrics_final.csv")
    for p in (fpath, ppath, mpath):
        if not p.exists():
            raise FileNotFoundError(f"Falta {p.relative_to(ROOT)}: este paso analiza la evaluación final ya hecha.")
    frozen = json.loads(fpath.read_text(encoding="utf-8"))
    train, test = load_split(cfg, "train"), load_split(cfg, "test")
    splits = get_splits(cfg, train)   # lee artifacts/splits.npz (no lo reescribe si existe)
    dev = splits["dev"]
    h_tr, h_te = predictor_hash(train), predictor_hash(test)
    exact = np.isin(h_te, h_tr)
    approx = np.isin(approx_predictor_hash(test), approx_predictor_hash(train))
    cuts = sensitivity_cuts(exact, approx)
    m = align_predictions(test, pd.read_csv(ppath))
    if not np.array_equal(m["coincide_con_train"].to_numpy(dtype=bool), exact):
        raise RuntimeError("Las coincidencias exactas recalculadas no son las que registró `evaluate`.")

    y = m[LABEL].to_numpy()
    keep = ("prevalencia_ataque", "average_precision", "f1_macro", "recall_ataque", "fpr", "roc_auc", "accuracy",
            "tp", "tn", "fp", "fn", "umbral")
    rows = []
    for name, info in frozen["modelos"].items():
        score = m[f"score_{name}"].to_numpy()
        for cut, mask in cuts.items():
            r = binary_metrics(y[mask], score[mask], info["umbral_validacion"])
            rows.append({"modelo": name, "etiqueta": info["etiqueta"], "corte": cut, "descripcion": SENS_CUTS[cut],
                         "n": r["n"], "ataques": r["tp"] + r["fn"], "normales": r["tn"] + r["fp"],
                         **{k: r[k] for k in keep}})
    df = pd.DataFrame(rows)

    # Comprobaciones de conteo y de coherencia con la evaluación original; si alguna falla no se escribe nada.
    checks = []
    def check(desc, ok):
        checks.append({"comprobacion": desc, "ok": bool(ok)})
    n = df.pivot(index="modelo", columns="corte", values="n")
    a = df.pivot(index="modelo", columns="corte", values="ataques")
    for t in (n, a):
        what = "filas" if t is n else "ataques"
        check(f"{what}: oficial = solo exactas + solo aproximadas + sin ninguna",
              (t["test_oficial"] == t["solo_exactas"] + t["solo_aproximadas"] + t["sin_exactas_ni_aproximadas"]).all())
        check(f"{what}: sin exactas = solo aproximadas + sin ninguna",
              (t["sin_exactas"] == t["solo_aproximadas"] + t["sin_exactas_ni_aproximadas"]).all())
    check("ataques + normales = filas en cada corte", (df["ataques"] + df["normales"] == df["n"]).all())
    check(f"oficial = {len(test):,} filas y {int(test[LABEL].sum()):,} ataques del CSV",
          (n["test_oficial"] == len(test)).all() and (a["test_oficial"] == test[LABEL].sum()).all())
    match_dev = np.isin(h_te, h_tr[dev])
    match_val = np.isin(h_te, h_tr[splits["val"]])
    check("ninguna combinación de predictores está a la vez en desarrollo y en validación", not (match_dev & match_val).any())
    old = pd.read_csv(mpath).query("umbral_tipo == 'validacion'").set_index(["modelo", "split"])
    diffs = [abs(df.set_index(["modelo", "corte"]).loc[(k, cut), col] - old.loc[(k, split), col])
             for k in frozen["modelos"] for cut, split in (("test_oficial", "test"), ("sin_exactas", "test_sin_coincidencias"))
             for col in ("n", "average_precision", "f1_macro", "recall_ataque", "fpr")]
    check("oficial y sin exactas reproducen results/metrics_final.csv (diferencia < 1e-12)", np.nanmax(diffs) < 1e-12)
    failed = [c["comprobacion"] for c in checks if not c["ok"]]
    if failed:
        raise RuntimeError(f"Comprobaciones fallidas; no se escribe nada: {failed}")

    # Partición interna de parada temprana del MLP: la misma llamada que hace scikit-learn (10 %, estratificada por
    # la etiqueta, sin grupos), repetida sobre desarrollo con cinco semillas. No es la partición exacta del modelo.
    frac = REGISTRY["mlp"].build(cfg["seed"]).validation_fraction
    y_dev, h_dev = train[LABEL].to_numpy()[dev], h_tr[dev]
    sims = []
    for seed in range(5):
        tr_i, va_i = train_test_split(np.arange(len(dev)), test_size=frac, stratify=y_dev, random_state=seed)
        sims.append(float(np.isin(h_dev[va_i], h_dev[tr_i]).mean()))

    meta = {
        "generado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "alcance": "Análisis descriptivo posterior a la evaluación única en test. Usa las predicciones históricas y el "
                   "umbral congelado de validación; no carga, ajusta ni selecciona modelos.",
        "entradas_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (fpath, ppath, raw_path(cfg, "train"),
                                                                          raw_path(cfg, "test"))},
        "criterio_exacto": "Los 42 predictores idénticos, valor a valor, a los de alguna fila del CSV oficial de "
                           "entrenamiento (desarrollo + validación). No intervienen id, label ni attack_cat.",
        "criterio_aproximado": {
            "redondeadas_a_1_cifra_significativa": NUMERIC, "comparadas_exactamente": CATEGORICAL,
            "redondeo": "numpy.round sobre x / 10^floor(log10 x) (mitad al par); el 0 se conserva",
            "caracter": "Exploratorio. Puede agrupar flujos distintos: p. ej. sttl 252 y 254 se vuelven 300, y "
                        "conteos ct_* de 15 a 25 se vuelven 20. Criterio fijado en la auditoría del 16 de noviembre "
                        "antes de calcularlo (allí unido con un nivel de 2 cifras; aquí solo 1 cifra).",
        },
        "coincidencias": {
            "filas_test": len(test), "exactas": int(exact.sum()),
            "combinaciones_exactas_distintas": int(len(np.unique(h_te[exact]))),
            "exactas_con_desarrollo": int((exact & match_dev).sum()),
            "exactas_solo_con_validacion": int((exact & match_val).sum()),
            "aproximadas_incluidas_exactas": int(approx.sum()), "solo_aproximadas": int((approx & ~exact).sum()),
            "sin_ninguna": int((~approx).sum()),
        },
        "identidad": "Los CSV no incluyen IP, puertos ni marcas de tiempo: no permiten saber si una coincidencia de "
                     "predictores es la misma conexión repetida o dos conexiones distintas con los mismos valores.",
        "mlp_parada_temprana": {
            "que_es": f"train_test_split(test_size={frac}, stratify=label) sobre las {len(dev):,} filas de desarrollo, "
                      "como hace MLPClassifier(early_stopping=True) dentro de cada ajuste; proporción de la validación "
                      "interna con una coincidencia exacta de predictores en el entrenamiento interno. Simulación con "
                      "semillas 0-4: no es la partición exacta del modelo guardado (allí se hace sobre cada fold).",
            "validation_fraction": frac, "proporciones": sims, "proporcion_media": float(np.mean(sims)),
        },
        "comprobaciones": checks,
    }
    df.to_csv(RESULTS / "sensibilidad_coincidencias.csv", index=False)
    write_json(RESULTS / "sensibilidad_coincidencias.json", meta)
    c = df[df["modelo"] == frozen["campeon"]].set_index("corte")
    log.info("Sensibilidad (%s): %s", frozen["campeon"],
             "; ".join(f"{k} n={r.n:,} AP={r.average_precision:.4f} F1m={r.f1_macro:.4f}" for k, r in c.iterrows()))
    log.info("%d de %d comprobaciones correctas. Escrito results/sensibilidad_coincidencias.csv y .json",
             len(checks), len(checks))
    return df


# ----------------------------------------------------------------------------- revisión rápida

def run_quick(cfg: dict, only: list[str] | None = None) -> dict:
    """Comparación rápida sobre una muestra común de desarrollo. No lee test ni escribe fuera de revision/quick."""
    out = ROOT / "revision" / "quick"
    t0 = time.time()
    run_search(cfg, "quick", "binary", only, out_dir=out)
    seconds = time.time() - t0
    df = pd.read_csv(search_path("binary", "quick", out))
    ok = df[df["status"] == "ok"]
    best = ok.loc[ok.groupby("model", sort=False)["mean_ap"].idxmax()].sort_values("mean_ap", ascending=False)
    cols = ["model", "params", "mean_ap", "std_ap", "mean_roc_auc", "mean_f1_macro", "mean_recall_ataque",
            "mean_especificidad", "fit_s_mean", "score_s_mean"]
    best[cols].to_csv(out / "resumen.csv", index=False)
    status = json.loads((out / "search_binary_quick_status.json").read_text(encoding="utf-8"))
    summary = {
        "alcance": "Revisión rápida: validación cruzada sobre una muestra del conjunto de desarrollo (CSV de "
                   "entrenamiento). No usa el test oficial ni la validación de decisión, y no es comparable con "
                   "los resultados finales (tamaño de entrenamiento distinto).",
        "filas": int(df["n_rows"].iloc[0]), "folds": int(df["n_folds"].iloc[0]),
        "configuraciones_en_tabla": len(df), "errores": int((df["status"] != "ok").sum()),
        "configuraciones_ejecutadas_ahora": sum(v["ejecutadas_ahora"] for v in status.values() if "ejecutadas_ahora" in v),
        "segundos_esta_ejecucion": round(seconds, 1),
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"), "versiones": _versions(),
        "mejor_por_modelo": best[cols].to_dict("records"),
    }
    write_json(out / "resumen.json", summary)
    log.info("Revisión rápida (muestra de desarrollo: %d filas, %d folds; NO es el test oficial):",
             summary["filas"], summary["folds"])
    for _, r in best.iterrows():
        log.info("  %-22s AP=%.4f ± %.4f  F1 macro=%.4f  ajuste=%.2fs/fold  %s", REGISTRY[r["model"]].label,
                 r["mean_ap"], r["std_ap"], r["mean_f1_macro"], r["fit_s_mean"], r["params"])
    log.info("Tiempo medido de esta ejecución: %.1f s (%d configuraciones ejecutadas ahora). Salidas en %s",
             seconds, summary["configuraciones_ejecutadas_ahora"], out.relative_to(ROOT))
    return summary
