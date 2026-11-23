"""Pruebas de humo de la app con el artefacto real disponible (final o de prueba). No entrenan nada."""
import pytest
from streamlit.testing.v1 import AppTest

from src.data import ROOT
from src.inference import find_frozen

PAGES = ["page_resumen", "page_monitor", "page_csv", "page_comparar", "page_explicar", "page_metodologia"]
HAS_DEMO = (ROOT / "data" / "demo" / "demo_records.csv").exists()


def _page(name: str, root: str):
    import sys
    sys.path.insert(0, root)
    import app
    getattr(app, name)()


def run_page(name: str) -> AppTest:
    return AppTest.from_function(_page, kwargs={"name": name, "root": str(ROOT)}, default_timeout=120).run()


@pytest.mark.parametrize("name", PAGES)
def test_pagina_carga_sin_excepciones(name):
    at = run_page(name)
    assert not at.exception, [e.value for e in at.exception]


def test_sin_modelo_no_hay_metricas_falsas():
    if find_frozen() is None:
        at = run_page("page_monitor")
        assert any("restaura" in w.value.lower() for w in at.warning) and not at.metric


@pytest.mark.skipif(not (HAS_DEMO and find_frozen()), reason="requiere modelo congelado y datos de demo")
def test_monitor_reproduce_y_oculta_la_verdad_por_defecto():
    at = run_page("page_monitor")
    at.button[0].click().run()                       # ▶ Iniciar: el fragmento avanza un tick
    labels = {m.label: m.value for m in at.metric}
    assert int(labels["Registros procesados"].replace(",", "")) > 0
    assert not any("Recall" in k for k in labels)    # sin revelar la verdad no hay recall ni FPR
    at.toggle[0].set_value(True).run()
    assert any("Recall" in m.label for m in at.metric)
