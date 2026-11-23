"""Pruebas de los riesgos metodológicos reales. Usan fixtures sintéticos (ver conftest.py)."""
import io

import joblib
import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data import FAMILY, FORBIDDEN_IN_X, ID_COL, LABEL, PREDICTORS, ROOT, make_folds, predictor_hash
from src.evaluation import binary_metrics, choose_threshold, predict_at
from src.inference import SchemaError, predict_frame, read_user_csv, validate_frame
from src.models import REGISTRY, build_pipeline, continuous_scores, standard_threshold
from src.preprocessing import TopKColumns, log1p_nonneg

from .conftest import synthetic_frame

FAST = ["logreg", "linsvc", "tree", "hgb", "gnb"]   # cubren los tres preprocesadores y ambos tipos de score


def fit(name, df):
    return build_pipeline(name, 42, min_frequency=5).fit(df[PREDICTORS], df[LABEL])


def test_etiquetas_e_id_fuera_de_los_predictores(synth):
    assert not FORBIDDEN_IN_X & set(PREDICTORS)
    assert len(PREDICTORS) == len(set(PREDICTORS)) == 42
    pipe = fit("logreg", synth)
    assert not FORBIDDEN_IN_X & set(pipe.feature_names_in_)


def test_preprocesamiento_se_aprende_solo_en_entrenamiento(synth):
    tr, te = synth.iloc[:400], synth.iloc[400:].copy()
    te["dur"] = te["dur"] * 1000   # si el escalador viera estas filas, su media cambiaría
    pipe = fit("logreg", tr)
    scaler = pipe["prep"].named_transformers_["num"]["escalar"]
    assert np.isclose(scaler.mean_[0], log1p_nonneg(tr["dur"]).mean())
    assert not np.isclose(scaler.mean_[0], log1p_nonneg(pd.concat([tr, te])["dur"]).mean())


def test_remuestreo_no_toca_validacion(synth):
    tr, va = synth.iloc[:400], synth.iloc[400:]
    base = build_pipeline("gnb", 42, min_frequency=5)
    pipe = ImbPipeline([("ros", RandomOverSampler(random_state=42)), *base.steps]).fit(tr[PREDICTORS], tr[LABEL])
    counts = pipe[-1].class_count_
    assert counts[0] == counts[1] == tr[LABEL].value_counts().max()   # el clasificador vio train balanceado
    assert len(pipe.predict(va[PREDICTORS])) == len(va)               # validación: mismas filas, sin remuestrear


def test_folds_comunes_y_sin_duplicados_cruzados(synth):
    df = pd.concat([synth, synth.iloc[:150]], ignore_index=True)       # duplicados de predictores
    a, b = make_folds(df, 3, 42), make_folds(df, 3, 42)
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))       # mismos índices para todo candidato
    h = predictor_hash(df)
    for tr, te in a:
        assert not set(h[tr]) & set(h[te])


@pytest.mark.parametrize("name", FAST)
def test_categorias_desconocidas_y_columnas_reordenadas(synth, frozen_stub, name):
    pipe = fit(name, synth)
    new = synth.iloc[:50].copy()
    expected = continuous_scores(pipe, new[PREDICTORS])[0]
    shuffled = new[list(reversed(new.columns))]
    X, y, fam, _ = validate_frame(shuffled, frozen_stub)
    assert list(X.columns) == PREDICTORS and y is not None and fam is not None
    assert np.allclose(continuous_scores(pipe, X)[0], expected)
    new.loc[new.index[:5], "proto"] = "protocolo_nuevo"
    X, _, _, notes = validate_frame(new, frozen_stub)
    assert any("no vistas" in n for n in notes)
    assert np.isfinite(continuous_scores(pipe, X)[0]).all()


def test_falta_de_columnas_da_error_util(synth, frozen_stub):
    with pytest.raises(SchemaError, match="sttl"):
        validate_frame(synth.drop(columns=["sttl", "proto"]), frozen_stub)
    with pytest.raises(SchemaError, match="no numéricos"):
        validate_frame(synth.assign(dur="abc"), frozen_stub)
    with pytest.raises(SchemaError, match="negativos"):
        validate_frame(synth.assign(sbytes=-1), frozen_stub)
    with pytest.raises(SchemaError, match="duplicadas"):
        read_user_csv(b"a,a,b\n1,2,3\n", 10)
    with pytest.raises(SchemaError, match="límite"):
        read_user_csv(synth.to_csv(index=False).encode(), 10)


@pytest.mark.parametrize("name", FAST)
def test_pipeline_guardado_y_cargado_predice_igual(synth, name):
    pipe = fit(name, synth)
    buf = io.BytesIO()
    joblib.dump(pipe, buf)
    buf.seek(0)
    again = joblib.load(buf)
    assert np.array_equal(continuous_scores(pipe, synth[PREDICTORS])[0], continuous_scores(again, synth[PREDICTORS])[0])


@pytest.mark.parametrize("name", FAST)
def test_score_alineado_con_la_clase_positiva(synth, name):
    pipe = fit(name, synth)
    score, kind = continuous_scores(pipe, synth[PREDICTORS])
    assert roc_auc_score(synth[LABEL], score) > 0.9          # score alto = ataque
    agree = (predict_at(score, standard_threshold(kind)) == pipe.predict(synth[PREDICTORS])).mean()
    assert agree > 0.99                                       # coherente con predict() del estimador


def test_umbral_cambia_clasificacion_pero_no_ap_ni_auc(synth):
    score, _ = continuous_scores(fit("logreg", synth), synth[PREDICTORS])
    y = synth[LABEL]
    lo, hi = binary_metrics(y, score, 0.05), binary_metrics(y, score, 0.95)
    assert lo["average_precision"] == hi["average_precision"] == average_precision_score(y, score)
    assert lo["roc_auc"] == hi["roc_auc"]
    assert lo["recall_ataque"] >= hi["recall_ataque"] and lo["fpr"] >= hi["fpr"]
    assert (lo["tp"], lo["fp"]) != (hi["tp"], hi["fp"])


def test_regla_de_umbral_y_denominadores_cero():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3])
    # F1 = 2/3 tanto en 0.8 (TP=2, FP=0) como en 0.3 (TP=4, FP=4): gana el de menor FPR.
    assert choose_threshold(y, s) == 0.8
    m = binary_metrics(np.ones(4, int), np.array([0.1, 0.2, 0.3, 0.4]), 0.5)
    assert np.isnan(m["roc_auc"]) and np.isnan(m["fpr"]) and np.isnan(m["precision_ataque"])
    assert m["recall_ataque"] == 0.0


def test_inferencia_compartida_app_y_cli(synth, frozen_stub):
    """La app y la CLI llaman a validate_frame + predict_frame: mismo registro, misma predicción."""
    pipe = fit("hgb", synth)
    X, _, _, _ = validate_frame(read_user_csv(synth.to_csv(index=False).encode(), 10_000), frozen_stub)
    out = predict_frame(pipe, X, 0.5)
    direct = pipe.predict_proba(synth[PREDICTORS])[:, 1]
    assert np.allclose(out["score"], direct)
    assert np.array_equal(out["prediccion"], (direct >= 0.5).astype(int))


def test_seleccion_de_variables_se_aprende_en_el_ajuste(synth):
    sel = TopKColumns(k=5).fit(synth[PREDICTORS], synth[LABEL])
    assert len(sel.columns_) == 5 and "sttl" in sel.columns_
    assert list(sel.transform(synth[PREDICTORS]).columns) == sel.columns_


def test_registro_cubre_las_familias_exigidas():
    core = [k for k, s in REGISTRY.items() if s.core and k != "dummy"]
    assert len(core) == 12
    assert {"logreg", "linsvc", "knn", "tree", "rf", "mlp"} <= set(core)


def test_fixtures_sinteticos_no_llegan_a_resultados_reales():
    assert (synthetic_frame(20)[ID_COL] < 0).all()
    for rel, col in [("results/predictions_test.csv.gz", ID_COL), ("data/demo/demo_records.csv", "id_test")]:
        path = ROOT / rel
        if path.exists():
            assert (pd.read_csv(path, usecols=[col])[col] > 0).all()
