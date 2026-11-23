"""Sensibilidad a coincidencias de predictores train-test.

Las pruebas unitarias usan datos SINTÉTICOS (conftest.synthetic_frame). Las marcadas «real» leen los resultados
guardados del proyecto y se omiten si no existen.
"""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.data import ROOT, approx_predictor_hash, load_config, predictor_hash
from src.experiments import align_predictions, sensitivity_cuts
from tests.conftest import synthetic_frame

RESULTS = ROOT / "results"
HAS_SENS = (RESULTS / "sensibilidad_coincidencias.json").exists()
HAS_RAW = all((ROOT / "data" / "raw" / f).exists()
              for f in ("UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv"))


# ------------------------------------------------------------------ criterio aproximado (sintético)

def test_aproximada_redondea_numericas_y_compara_categoricas_exactas():
    a = synthetic_frame(4, seed=1)
    b = a.copy()
    a.loc[0, "sttl"], b.loc[0, "sttl"] = 254, 252                     # ambos → 300: misma clave aproximada
    b.loc[1, "proto"] = "zzz"                                         # categórica distinta: nunca coincide
    ha, hb = approx_predictor_hash(a), approx_predictor_hash(b)
    assert ha[0] == hb[0] and predictor_hash(a)[0] != predictor_hash(b)[0]
    assert ha[1] != hb[1]
    assert (ha[2:] == hb[2:]).all()


def test_toda_coincidencia_exacta_es_aproximada():
    tr, te = synthetic_frame(300, seed=2), synthetic_frame(200, seed=3)
    te.iloc[:50, :] = tr.iloc[:50, :].to_numpy()                     # 50 copias exactas
    exact = np.isin(predictor_hash(te), predictor_hash(tr))
    approx = np.isin(approx_predictor_hash(te), approx_predictor_hash(tr))
    assert exact[:50].all() and not (exact & ~approx).any()


# ------------------------------------------------------------------ cortes (sintético)

def test_cortes_particionan_la_prueba_y_solo_aproximadas_excluye_exactas():
    rng = np.random.default_rng(0)
    approx = rng.random(1000) < 0.3
    exact = approx & (rng.random(1000) < 0.5)
    c = sensitivity_cuts(exact, approx)
    assert c["test_oficial"].sum() == c["solo_exactas"].sum() + c["solo_aproximadas"].sum() + c["sin_exactas_ni_aproximadas"].sum()
    assert c["sin_exactas"].sum() == c["solo_aproximadas"].sum() + c["sin_exactas_ni_aproximadas"].sum()
    assert not (c["solo_aproximadas"] & exact).any()
    assert not (c["solo_exactas"] & c["solo_aproximadas"]).any()


def test_cortes_rechazan_exacta_que_no_es_aproximada():
    with pytest.raises(ValueError):
        sensitivity_cuts(np.array([True, False]), np.array([False, False]))


# ------------------------------------------------------------------ unión por id (sintético)

def _preds(test):
    return pd.DataFrame({"id": test["id"], "label": test["label"], "score_x": np.arange(len(test), dtype=float)})


def test_union_por_id_no_depende_del_orden():
    test = synthetic_frame(50, seed=4)
    preds = _preds(test)
    shuffled = preds.sample(frac=1, random_state=0)
    a, b = align_predictions(test, preds), align_predictions(test, shuffled)
    assert (a["id"].to_numpy() == test["id"].to_numpy()).all()
    assert (a["score_x"].to_numpy() == b["score_x"].to_numpy()).all()


@pytest.mark.parametrize("dano", ["id_repetido", "id_ajeno", "etiqueta"])
def test_union_por_id_rechaza_predicciones_incoherentes(dano):
    test = synthetic_frame(50, seed=5)
    preds = _preds(test)
    if dano == "id_repetido":
        preds.loc[1, "id"] = preds.loc[0, "id"]
    elif dano == "id_ajeno":
        preds.loc[0, "id"] = 10**9
    else:
        preds.loc[0, "label"] = 1 - preds.loc[0, "label"]
    with pytest.raises(ValueError):
        align_predictions(test, preds)


# ------------------------------------------------------------------ resultados guardados (real)

@pytest.mark.skipif(not HAS_SENS, reason="requiere results/sensibilidad_coincidencias.* (--stage sensitivity)")
def test_tabla_guardada_cuadra_y_reproduce_la_evaluacion_original():
    df = pd.read_csv(RESULTS / "sensibilidad_coincidencias.csv")
    meta = json.loads((RESULTS / "sensibilidad_coincidencias.json").read_text(encoding="utf-8"))
    assert all(c["ok"] for c in meta["comprobaciones"])
    for col in ("n", "ataques"):
        t = df.pivot(index="modelo", columns="corte", values=col)
        assert (t["test_oficial"] == t["solo_exactas"] + t["solo_aproximadas"] + t["sin_exactas_ni_aproximadas"]).all()
    assert (df["ataques"] + df["normales"] == df["n"]).all()
    co = meta["coincidencias"]
    assert co["exactas"] == co["exactas_con_desarrollo"] + co["exactas_solo_con_validacion"]
    old = pd.read_csv(RESULTS / "metrics_final.csv").query("umbral_tipo == 'validacion'").set_index(["modelo", "split"])
    new = df.set_index(["modelo", "corte"])
    frozen = json.loads((ROOT / "artifacts" / "final" / "frozen.json").read_text(encoding="utf-8"))
    for k, info in frozen["modelos"].items():
        assert new.loc[(k, "test_oficial"), "umbral"] == info["umbral_validacion"]     # umbral congelado
        for cut, split in (("test_oficial", "test"), ("sin_exactas", "test_sin_coincidencias")):
            for col in ("n", "average_precision", "f1_macro", "recall_ataque", "fpr"):
                assert abs(new.loc[(k, cut), col] - old.loc[(k, split), col]) < 1e-12


@pytest.mark.skipif(not HAS_SENS, reason="requiere results/sensibilidad_coincidencias.*")
def test_reporte_lee_la_tabla_guardada_sin_data_raw(monkeypatch):
    from src import reporting

    real_read = pd.read_csv

    def sin_datos(path, *a, **k):
        assert "raw" not in str(path), "el reporte no debe leer data/raw"
        return real_read(path, *a, **k)
    monkeypatch.setattr(pd, "read_csv", sin_datos)
    R = reporting._load_final()
    md = reporting.build_markdown(load_config(), R)
    assert "Tabla 7." in md and "Anexo F." in md and "pendiente" not in md.split("Tabla 7.")[0][-2000:]


@pytest.mark.skipif(not (HAS_SENS and HAS_RAW), reason="requiere data/raw y la evaluación final")
def test_etapa_sensitivity_no_toca_modelos_ni_resultados_originales():
    import proyecto_final

    skip = {"run.log", "sensibilidad_coincidencias.csv", "sensibilidad_coincidencias.json"}
    def digest():
        return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for d in (ROOT / "artifacts", RESULTS, ROOT / "data" / "demo")
                for p in sorted(d.rglob("*")) if p.is_file() and p.name not in skip}
    before = digest()
    assert proyecto_final.main(["--stage", "sensitivity"]) == 0
    assert digest() == before
