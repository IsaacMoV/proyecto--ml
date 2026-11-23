"""Comprobaciones dinámicas de fugas: observan qué reciben realmente fit/transform/predict.

    python -m pytest auditoria_leakage/tests -q -p no:cacheprovider        (desde la raíz del proyecto)

Alcance: las pruebas con `synth` verifican MECANISMOS del código actual sobre datos sintéticos, en directorios
temporales. No demuestran por sí solas cómo se ejecutó el experimento del 15 de noviembre; eso lo cubren los
scripts 01 y 02 con los datos y artefactos reales. Ninguna prueba escribe en el proyecto.
"""
import hashlib
import json
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

from src import data, experiments
from src.data import CATEGORICAL, FAMILY, FORBIDDEN_IN_X, ID_COL, LABEL, PREDICTORS, ROOT, make_folds, predictor_hash
from src.models import build_pipeline, continuous_scores
from src.preprocessing import TopKColumns, log1p_nonneg, make_preprocessor
from tests.conftest import synthetic_frame

FINAL = ROOT / "artifacts" / "final"
HAS_FINAL = (FINAL / "frozen.json").exists() and (ROOT / "data" / "demo" / "demo_records.csv").exists()


class Spy(BaseEstimator, TransformerMixin):
    """Primer paso de un pipeline: anota columnas e índice de las filas que recibe. LOG es de clase para sobrevivir a clone()."""
    LOG: list = []

    def fit(self, X, y=None):
        Spy.LOG.append(("fit", list(X.columns), X.index.to_numpy().copy()))
        return self

    def transform(self, X):
        Spy.LOG.append(("transform", list(X.columns), X.index.to_numpy().copy()))
        return X


def spied(name, **kw):
    return Pipeline([("spy", Spy()), *build_pipeline(name, 42, min_frequency=5, **kw).steps])


def digest(obj) -> str:
    return hashlib.sha256(pickle.dumps(obj)).hexdigest()


# ------------------------------------------------------------------ filas que recibe fit en la validación cruzada

def test_fit_recibe_solo_las_filas_de_entrenamiento_del_fold(synth_dup):
    X, y = synth_dup[PREDICTORS], synth_dup[LABEL]
    folds = make_folds(synth_dup, 3, 42)
    Spy.LOG.clear()
    row = experiments._cv_row(spied("logreg"), X, y, folds, "binary", 1)     # la misma función que usa la búsqueda
    assert row["status"] == "ok"
    fits = [e[2] for e in Spy.LOG if e[0] == "fit"]
    assert len(fits) == len(folds)
    h = predictor_hash(synth_dup)
    for seen, (tr, te) in zip(fits, folds):
        assert np.array_equal(np.sort(seen), np.sort(tr))             # exactamente el entrenamiento del fold
        assert not np.intersect1d(seen, te).size                      # ninguna fila de validación del fold
        assert not np.intersect1d(h[seen], h[te]).size                # ni un duplicado suyo
    scored = [e[2] for e in Spy.LOG if e[0] == "transform"]
    assert any(np.array_equal(np.sort(s), np.sort(folds[0][1])) for s in scored)   # la validación solo se transforma


def test_cada_fold_ajusta_sus_propios_transformadores(synth_dup):
    X, y = synth_dup[PREDICTORS], synth_dup[LABEL]
    folds = make_folds(synth_dup, 3, 42)
    cv = cross_validate(build_pipeline("logreg", 42, min_frequency=5), X, y, cv=folds, scoring="average_precision",
                        return_estimator=True)
    means = []
    for est, (tr, te) in zip(cv["estimator"], folds):
        num = est["prep"].named_transformers_["num"]
        assert np.allclose(num["escalar"].mean_[0], log1p_nonneg(X["dur"].iloc[tr]).mean())       # aprendido en su train
        assert not np.isclose(num["escalar"].mean_[0], log1p_nonneg(X["dur"]).mean(), rtol=0, atol=1e-12)   # no en todo
        assert np.array_equal(num["imputar"].statistics_, X.iloc[tr].drop(columns=CATEGORICAL).median().to_numpy())
        means.append(num["escalar"].mean_[0])
    assert len({id(e) for e in cv["estimator"]}) == 3 and len(set(means)) == 3   # objetos y estadísticas distintos por fold


def test_seleccion_de_variables_se_reaprende_en_cada_fold(synth_dup, monkeypatch):
    X, y = synth_dup[PREDICTORS], synth_dup[LABEL]
    folds = make_folds(synth_dup, 3, 42)
    seen, orig = [], TopKColumns.fit

    def spy_fit(self, X, y):
        seen.append(X.index.to_numpy().copy())
        return orig(self, X, y)
    monkeypatch.setattr(TopKColumns, "fit", spy_fit)
    pipe = Pipeline([("sel", TopKColumns(k=5)), *build_pipeline("tree", 42, min_frequency=5).steps])   # como en run_ablations
    assert experiments._cv_row(pipe, X, y, folds, "binary", 1)["status"] == "ok"
    assert len(seen) == 3
    for s, (tr, te) in zip(seen, folds):
        assert np.array_equal(np.sort(s), np.sort(tr)) and not np.intersect1d(s, te).size


def test_remuestreo_solo_en_entrenamiento_y_nunca_al_puntuar(synth_dup):
    from imblearn.over_sampling import RandomOverSampler
    from imblearn.pipeline import Pipeline as ImbPipeline

    class CountingNB(GaussianNB):
        LOG: list = []

        def fit(self, X, y):
            CountingNB.LOG.append(("fit", np.bincount(np.asarray(y)).tolist()))
            return super().fit(X, y)

        def predict_proba(self, X):
            CountingNB.LOG.append(("score", len(X)))
            return super().predict_proba(X)

        def predict(self, X):
            CountingNB.LOG.append(("score", len(X)))
            return super().predict(X)

    X, y = synth_dup[PREDICTORS], synth_dup[LABEL]
    folds = make_folds(synth_dup, 3, 42)
    pipe = ImbPipeline([("ros", RandomOverSampler(random_state=42)), ("prep", make_preprocessor("scaled", 5)),
                        ("clf", CountingNB())])                                # misma construcción que run_ablations
    assert experiments._cv_row(pipe, X, y, folds, "binary", 1)["status"] == "ok"
    fits = [e[1] for e in CountingNB.LOG if e[0] == "fit"]
    for counts, (tr, te) in zip(fits, folds):
        majority = int(y.iloc[tr].value_counts().max())
        assert counts == [majority, majority]                                   # el clasificador vio train balanceado
    sizes = {e[1] for e in CountingNB.LOG if e[0] == "score"}
    assert sizes <= {len(te) for _, te in folds}                                # al puntuar: filas originales, sin remuestrear


@pytest.mark.parametrize("name", ["logreg", "tree", "hgb", "gnb", "linsvc"])
def test_transformar_y_predecir_no_reaprende(synth, name):
    pipe = build_pipeline(name, 42, min_frequency=5).fit(synth[PREDICTORS], synth[LABEL])
    before = digest(pipe)
    new = synthetic_frame(200, seed=7)[PREDICTORS]
    new.loc[:20, "proto"] = "categoria_nueva"
    new["sbytes"] = new["sbytes"] * 1e6                     # si algo se reajustara, medias y medianas cambiarían
    pipe.predict(new)
    continuous_scores(pipe, new)
    assert digest(pipe) == before


# ------------------------------------------------------------------ la búsqueda real del proyecto, espiada en un sandbox

def _sandbox(tmp_path, monkeypatch, with_test="normal"):
    """Proyecto mínimo en tmp_path con datos sintéticos. Redirige todas las rutas de src.data y src.experiments."""
    root = tmp_path
    (root / "raw").mkdir(parents=True)
    (root / "results").mkdir()
    synthetic_frame(600, seed=0).to_csv(root / "raw" / "train.csv", index=False)
    if with_test != "ausente":
        te = synthetic_frame(300, seed=1)
        if with_test == "etiquetas_invertidas":
            te[LABEL] = 1 - te[LABEL]
            te[FAMILY] = np.where(te[LABEL] == 1, "Generic", "Normal")
        te.to_csv(root / "raw" / "test.csv", index=False)
    monkeypatch.setattr(data, "ROOT", root)
    monkeypatch.setattr(experiments, "ROOT", root)
    monkeypatch.setattr(experiments, "RESULTS", root / "results")
    monkeypatch.setattr(experiments, "CODE_FILES", ())
    return {"seed": 42, "n_jobs": 1, "validation_fraction": 0.2, "onehot_min_frequency": 5, "tie_tolerance_ap": 0.001,
            "permutation_repeats": 1, "bootstrap_resamples": 5, "demo": {"representative_rows": 40, "scenario_rows": 30},
            "data": {"raw_dir": "raw", "train_file": "train.csv", "test_file": "test.csv"},
            "profiles": {"final": {"sample_rows": None, "folds": 2, "n_configs": 2, "budget_min_per_model": 1,
                                   "models": ["dummy", "logreg", "tree", "gnb"], "multiclass_models": ["tree"],
                                   "multiclass_folds": 2, "multiclass_n_configs": 1}}}


def test_busqueda_binaria_y_multiclase_nunca_reciben_etiquetas_id_ni_validacion(tmp_path, monkeypatch):
    cfg = _sandbox(tmp_path, monkeypatch, with_test="ausente")           # sin CSV de test: la búsqueda no lo necesita
    orig = experiments.build_pipeline
    monkeypatch.setattr(experiments, "build_pipeline",
                        lambda *a, **k: Pipeline([("spy", Spy()), *orig(*a, **k).steps]))
    Spy.LOG.clear()
    experiments.run_search(cfg, "final", "binary")
    experiments.run_search(cfg, "final", "multiclass")
    assert Spy.LOG, "el espía no vio ningún ajuste"
    train = data.load_split(cfg, "train")
    sp = np.load(tmp_path / "artifacts" / "splits.npz")
    dev_df = train.iloc[sp["dev"]].reset_index(drop=True)
    h_dev, h_val = predictor_hash(dev_df), predictor_hash(train.iloc[sp["val"]])
    for kind, cols, idx in Spy.LOG:
        assert cols == PREDICTORS and not FORBIDDEN_IN_X & set(cols)       # ni label, ni attack_cat, ni id
        assert idx.max() < len(dev_df)                                    # solo filas de desarrollo
        assert not np.intersect1d(h_dev[idx], h_val).size                 # ningún duplicado de la validación de decisión
    for task in ("binary", "multiclass"):
        table = pd.read_csv(tmp_path / "results" / f"search_{task}_final.csv")
        assert (table["status"] == "ok").all() and (table["n_rows"] == len(dev_df)).all()


def _run_until_frozen(tmp_path, monkeypatch, with_test):
    cfg = _sandbox(tmp_path, monkeypatch, with_test)
    asked, orig = [], data.load_split
    monkeypatch.setattr(experiments, "load_split", lambda c, split: (asked.append(split), orig(c, split))[1])
    monkeypatch.setattr(data, "load_split", lambda c, split: (asked.append(split), orig(c, split))[1])
    experiments.run_search(cfg, "final", "binary")
    experiments.run_search(cfg, "final", "multiclass")
    frozen = experiments.freeze(cfg, "final")
    assert "test" not in asked, "búsqueda o congelación leyeron el CSV de test"
    stable = {k: {f: v[f] for f in ("params", "umbral_validacion", "val_ap", "val_f1_ataque", "val_fpr", "sha256", "cv_ap_media")}
              for k, v in frozen["modelos"].items()}
    vals = pd.read_csv(tmp_path / "results" / "predictions_val_final.csv.gz")
    return cfg, frozen, stable, vals


def test_etiquetas_de_test_no_cambian_pipeline_campeon_ni_umbral(tmp_path, monkeypatch):
    """Mismo flujo (búsqueda → congelación) con test normal, con etiquetas de test invertidas y sin CSV de test."""
    runs = {}
    for variant in ("normal", "etiquetas_invertidas", "ausente"):
        runs[variant] = _run_until_frozen(tmp_path / variant, monkeypatch, variant)
    _, f0, s0, v0 = runs["normal"]
    for variant in ("etiquetas_invertidas", "ausente"):
        _, f, s, v = runs[variant]
        assert s == s0                                                     # hiperparámetros, umbrales, AP y hash de cada pipeline
        assert f["empatados_en_validacion"] == f0["empatados_en_validacion"]
        assert f["multiclase"]["campeon"] == f0["multiclase"]["campeon"]
        pd.testing.assert_frame_equal(v, v0)                               # scores de validación idénticos
    if len(f0["empatados_en_validacion"]) == 1:                            # con empate decide la latencia medida (ruidosa)
        assert runs["etiquetas_invertidas"][1]["campeon"] == runs["ausente"][1]["campeon"] == f0["campeon"]


def test_evaluar_no_ajusta_ni_modifica_lo_congelado(tmp_path, monkeypatch):
    out = {}
    for variant in ("normal", "etiquetas_invertidas"):
        cfg, frozen, _, _ = _run_until_frozen(tmp_path / variant, monkeypatch, variant)
        adir = tmp_path / variant / "artifacts" / "final"
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(adir.rglob("*")) if p.is_file()}
        with monkeypatch.context() as m:
            def no_fit(*a, **k):
                raise AssertionError("evaluate no debe ajustar nada")
            m.setattr(Pipeline, "fit", no_fit)
            experiments.evaluate(cfg)
        after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(adir.rglob("*")) if p.is_file()}
        assert before == after                                              # frozen.json y pipelines intactos
        met = pd.read_csv(tmp_path / variant / "results" / "metrics_final.csv")
        out[variant] = met[(met["modelo"] == "logreg") & (met["umbral_tipo"] == "validacion")].set_index("split")
    a, b = out["normal"], out["etiquetas_invertidas"]
    assert a.loc["test", "umbral"] == b.loc["test", "umbral"]                # el umbral no depende de test
    assert a.loc["validacion", "accuracy"] == b.loc["validacion", "accuracy"]
    assert abs(a.loc["test", "accuracy"] + b.loc["test", "accuracy"] - 1) < 1e-12   # solo cambia la métrica de test


# ------------------------------------------------------------------ early stopping del MLP

def _inner_split_overlap(monkeypatch, fit):
    """Filas de la validación interna del MLP que tienen una fila idéntica en su entrenamiento interno."""
    import sklearn.neural_network._multilayer_perceptron as mlp_mod
    seen, orig = {}, mlp_mod.train_test_split

    def spy(X, y, **kw):
        out = orig(X, y, **kw)
        tr = {r.tobytes() for r in np.ascontiguousarray(out[0])}
        seen["n_val"] = len(out[1])
        seen["twins"] = sum(r.tobytes() in tr for r in np.ascontiguousarray(out[1]))
        return out
    monkeypatch.setattr(mlp_mod, "train_test_split", spy)
    fit()
    return seen


def test_mlp_early_stopping_interno_no_respeta_grupos_HALLAZGO(synth_dup, monkeypatch):
    """Documenta el defecto: la partición interna de scikit-learn reparte duplicados a ambos lados."""
    pipe = build_pipeline("mlp", 42, min_frequency=5)
    seen = _inner_split_overlap(monkeypatch, lambda: pipe.fit(synth_dup[PREDICTORS], synth_dup[LABEL]))
    assert seen["n_val"] == 90 and seen["twins"] > 0


def test_mlp_el_defecto_no_alcanza_al_fold_externo(synth_dup):
    """La partición interna sale del entrenamiento del fold: la validación externa sigue aislada por grupos."""
    folds = make_folds(synth_dup, 3, 42)
    Spy.LOG.clear()
    experiments._cv_row(spied("mlp"), synth_dup[PREDICTORS], synth_dup[LABEL], folds, "binary", 1)
    h = predictor_hash(synth_dup)
    for seen, (tr, te) in zip([e[2] for e in Spy.LOG if e[0] == "fit"], folds):
        assert not np.intersect1d(h[seen], h[te]).size


def test_correccion_mlp_agrupado_separa_duplicados(synth_dup):
    from correccion.mlp_agrupado import GroupedEarlyStoppingMLP, row_groups
    from sklearn.metrics import roc_auc_score
    Z = make_preprocessor("scaled", 5).fit_transform(synth_dup[PREDICTORS])
    clf = GroupedEarlyStoppingMLP(hidden_layer_sizes=(16,), max_iter=20).fit(Z, synth_dup[LABEL])
    g = row_groups(Z)
    assert not np.intersect1d(g[clf.inner_train_], g[clf.inner_val_]).size
    assert roc_auc_score(synth_dup[LABEL], clf.predict_proba(Z)[:, 1]) > 0.9


# ------------------------------------------------------------------ artefactos reales: demo y app solo infieren

@pytest.mark.skipif(not HAS_FINAL, reason="requiere la ejecución final y los datos de demo")
def test_real_etiquetas_y_orden_no_afectan_a_los_scores_del_campeon():
    from src.inference import find_frozen, load_champion, predict_frame, validate_frame
    frozen = find_frozen()
    pipe = load_champion(frozen)
    demo = pd.read_csv(ROOT / "data" / "demo" / "demo_records.csv").head(800)
    thr = frozen["modelos"][frozen["campeon"]]["umbral_validacion"]
    X, y, fam, _ = validate_frame(demo, frozen)
    base = predict_frame(pipe, X, thr)["score"].to_numpy()
    assert list(X.columns) == PREDICTORS == list(pipe.feature_names_in_)
    tampered = demo.copy()
    tampered[LABEL] = 1 - tampered[LABEL]
    tampered[FAMILY] = "Worms"
    tampered["id_test"] = -1
    X2 = validate_frame(tampered, frozen)[0]
    pd.testing.assert_frame_equal(X, X2)                                   # las etiquetas no llegan a X
    assert np.array_equal(predict_frame(pipe, X2, thr)["score"].to_numpy(), base)
    perm = np.random.default_rng(0).permutation(len(X))
    assert np.array_equal(predict_frame(pipe, X.iloc[perm], thr)["score"].to_numpy(), base[perm])   # el orden no es un predictor


@pytest.mark.skipif(not HAS_FINAL, reason="requiere la ejecución final y los datos de demo")
def test_real_la_app_infiere_sin_ajustar_nada(monkeypatch):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder
    from streamlit.testing.v1 import AppTest

    def no_fit(*a, **k):
        raise AssertionError("la app no debe ajustar nada")
    for cls in (Pipeline, ColumnTransformer, SimpleImputer, OneHotEncoder, GradientBoostingClassifier):
        monkeypatch.setattr(cls, "fit", no_fit)
        if hasattr(cls, "fit_transform"):
            monkeypatch.setattr(cls, "fit_transform", no_fit)
    champion = FINAL / "champion.joblib"
    before = hashlib.sha256(champion.read_bytes()).hexdigest()

    def _page(name: str, root: str):
        import sys
        sys.path.insert(0, root)
        import app
        getattr(app, name)()

    for name in ("page_resumen", "page_monitor", "page_csv", "page_explicar", "page_comparar"):
        at = AppTest.from_function(_page, kwargs={"name": name, "root": str(ROOT)}, default_timeout=120).run()
        assert not at.exception, (name, [e.value for e in at.exception])
        if name == "page_monitor":
            at.button[0].click().run()                                     # Iniciar: infiere un lote
            assert not at.exception
            assert int({m.label: m.value for m in at.metric}["Registros procesados"].replace(",", "")) > 0
    assert hashlib.sha256(champion.read_bytes()).hexdigest() == before


# ------------------------------------------------------------------ control positivo: las pruebas sí detectan una fuga

def test_control_positivo_folds_sin_grupos_si_cruzan_duplicados(synth_dup):
    """Con una partición NO agrupada, la misma comprobación de hashes encuentra duplicados a ambos lados."""
    from sklearn.model_selection import StratifiedKFold
    h = predictor_hash(synth_dup)
    leaky = list(StratifiedKFold(3, shuffle=True, random_state=42).split(synth_dup, synth_dup[LABEL]))
    assert any(np.intersect1d(h[tr], h[te]).size for tr, te in leaky)
    assert not any(np.intersect1d(h[tr], h[te]).size for tr, te in make_folds(synth_dup, 3, 42))
