"""Pruebas de la revisión rápida y de las protecciones de la ejecución final. No entrenan el modelo final."""
import hashlib
import re

import numpy as np
import pytest

import proyecto_final
from src import data, experiments
from src.data import ROOT, load_config
from src.inference import find_frozen

FINAL = ROOT / "artifacts" / "final"
HAS_FINAL = (FINAL / "frozen.json").exists() and (ROOT / "data" / "demo" / "demo_records.csv").exists()
HAS_TRAIN = (ROOT / "data" / "raw" / "UNSW_NB15_training-set.csv").exists()


def _digest(*dirs) -> dict:
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for d in dirs for p in sorted(d.rglob("*")) if p.is_file() and p.name != "run.log"}


@pytest.mark.skipif(not HAS_FINAL, reason="requiere el modelo congelado y los datos de demo")
def test_demo_solo_predice_y_no_toca_artefactos(monkeypatch):
    from sklearn.pipeline import Pipeline

    def no_fit(*a, **k):
        raise AssertionError("la etapa demo no debe ajustar nada")
    monkeypatch.setattr(Pipeline, "fit", no_fit)
    for name in ("run_search", "freeze", "evaluate", "run_ablations"):
        monkeypatch.setattr(experiments, name, no_fit)
    before = _digest(FINAL, ROOT / "results", ROOT / "data" / "demo")
    assert proyecto_final.main(["--stage", "demo"]) == 0
    assert before == _digest(FINAL, ROOT / "results", ROOT / "data" / "demo")
    import json
    res = json.loads((ROOT / "revision" / "demo" / "resumen.json").read_text(encoding="utf-8"))
    assert 0 < res["n"] <= 1000 and "MUESTRA" in res["alcance"] and "test completo" in res["alcance"]
    assert res["campeon_sha256_verificado"] == find_frozen()["campeon_sha256"]


@pytest.mark.skipif(not (HAS_FINAL and HAS_TRAIN), reason="requiere la ejecución final y el CSV de entrenamiento")
@pytest.mark.parametrize("stage", ["freeze", "tune"])
def test_ejecucion_final_congelada_no_se_sobrescribe(stage):
    before = _digest(FINAL, ROOT / "results")
    assert proyecto_final.main(["--stage", stage, "--profile", "final"]) == 1
    assert before == _digest(FINAL, ROOT / "results")


def test_quick_no_incluye_knn_ni_usa_test():
    quick = load_config()["profiles"]["quick"]
    assert set(quick["models"]) == {"dummy", "logreg", "tree", "hgb"}
    assert quick["folds"] == 2 and quick["n_configs"] == 2 and quick["sample_rows"] == 5000
    src = (ROOT / "src" / "experiments.py").read_text(encoding="utf-8")
    body = src[src.index("def run_quick"):]
    assert '"test"' not in body and "evaluate(" not in body and "freeze(" not in body


def test_particion_guardada_no_se_regenera_si_cambia_validation_fraction(tmp_path, monkeypatch, synth):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    (tmp_path / "raw").mkdir()
    synth.to_csv(tmp_path / "raw" / "train.csv", index=False)
    cfg = {"seed": 42, "validation_fraction": 0.2, "data": {"raw_dir": "raw", "train_file": "train.csv"}}
    first = data.get_splits(cfg, synth)
    saved = np.load(tmp_path / "artifacts" / "splits.npz")
    assert float(saved["validation_fraction"]) == 0.2
    assert np.array_equal(first["val"], data.get_splits(cfg, synth)["val"])      # se reutiliza
    stamp = (tmp_path / "artifacts" / "splits.npz").stat().st_mtime_ns
    for changed in ({"validation_fraction": 0.5}, {"seed": 7}):
        with pytest.raises(RuntimeError, match="No se sobrescribe"):
            data.get_splits({**cfg, **changed}, synth)
    assert (tmp_path / "artifacts" / "splits.npz").stat().st_mtime_ns == stamp


def test_clave_de_cache_depende_de_datos_config_particiones_y_codigo(tmp_path, monkeypatch, synth):
    monkeypatch.setattr(experiments, "raw_path", lambda cfg, split: tmp_path / "train.csv")
    synth.to_csv(tmp_path / "train.csv", index=False)
    cfg = {"seed": 42, "validation_fraction": 0.2, "onehot_min_frequency": 20, "profiles": {"p": {"sample_rows": None}}}
    folds = data.make_folds(synth, 2, 42)
    base = experiments.run_context(cfg, "p", "binary", synth, folds)
    assert base["id"] == experiments.run_context(cfg, "p", "binary", synth, folds)["id"]
    assert base["id"] != experiments.run_context({**cfg, "validation_fraction": 0.3}, "p", "binary", synth, folds)["id"]
    assert base["id"] != experiments.run_context(cfg, "p", "binary", synth, data.make_folds(synth, 2, 7))["id"]
    synth.iloc[:-1].to_csv(tmp_path / "train.csv", index=False)                  # otro archivo de datos
    assert base["id"] != experiments.run_context(cfg, "p", "binary", synth, folds)["id"]
    synth.to_csv(tmp_path / "train.csv", index=False)
    monkeypatch.setattr(experiments, "CODE_FILES", ("models.py",))               # otra versión del código
    assert base["id"] != experiments.run_context(cfg, "p", "binary", synth, folds)["id"]


def test_archivos_de_requirements_referenciados_existen():
    names = set()
    for path in [ROOT / "README.md", ROOT / "proyecto_final.py", ROOT / "app.py", *(ROOT / "docs").glob("*.md"),
                 *ROOT.glob("requirements*.txt"), *(ROOT / "src").glob("*.py")]:
        names |= set(re.findall(r"requirements[\w-]*\.txt", path.read_text(encoding="utf-8")))
    assert {"requirements.txt", "requirements-full.txt", "requirements-dev.txt"} <= names
    missing = sorted(n for n in names if not (ROOT / n).exists())
    assert not missing, f"se mencionan archivos de requirements que no existen: {missing}"
    light = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "imbalanced-learn" not in light and "xgboost" not in light       # la demo no arrastra la reproducción


@pytest.mark.skipif(not HAS_FINAL, reason="requiere la ejecución final")
def test_filas_posteriores_a_la_congelacion_se_excluyen_por_fecha():
    import json

    import pandas as pd
    frozen = json.loads((FINAL / "frozen.json").read_text(encoding="utf-8"))
    search = pd.read_csv(ROOT / "results" / "search_binary_final.csv")
    late = pd.to_datetime(search["timestamp"]) > pd.Timestamp(frozen["congelado"])
    original = search[~late & (search["status"] == "ok")].groupby("model").size()
    report = (ROOT / "reports" / "reporte_tecnico.md").read_text(encoding="utf-8")
    assert f"| k-NN | {original['knn']} |" in report            # el recuento es el del experimento original
    if late.any():
        assert "posteriores al experimento original" in report and "no por su resultado" in report
        for stamp in search.loc[late, "timestamp"]:
            assert stamp in report                               # cada fila posterior queda declarada


# ------------------------------------------------------------------ requisitos de la consigna en el reporte

def test_diccionario_cubre_exactamente_los_predictores():
    from src.reporting import DICTIONARY
    assert [v for v, *_ in DICTIONARY] == data.PREDICTORS
    assert all(desc.strip() for *_, desc in DICTIONARY)


@pytest.mark.skipif(not HAS_FINAL, reason="requiere la ejecución final")
def test_reporte_incluye_diccionario_metricas_de_entrenamiento_y_figuras_de_eda():
    from src import reporting
    md = reporting.build_markdown(load_config(), reporting._load_final())   # sin data/raw ni predictions_*.csv.gz
    for var in data.PREDICTORS:
        assert f"| `{var}` |" in md
    annex_h = md.split("## Anexo H.")[1]
    assert annex_h.count("| Dummy (baseline) |") == 2                       # resustitución y validación
    for fig in ("eda_correlacion.png", "eda_objetivo.png", "eda_faltantes_ceros.png"):
        assert f"figures/{fig}" in md
    assert md.index("\\newpage") < md.index("## Resumen ejecutivo")        # portada en página propia
