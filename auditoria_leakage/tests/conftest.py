"""Fixtures de la auditoría. Los datos `synth` son SINTÉTICOS (id negativo): prueban mecanismos del código actual,
no la ejecución histórica. Las pruebas marcadas «real» usan los artefactos y CSV reales en modo solo lectura."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "auditoria_leakage"))
sys.dont_write_bytecode = True

from tests.conftest import synthetic_frame  # noqa: E402  (fixture sintético del propio proyecto)


@pytest.fixture(scope="session")
def synth():
    return synthetic_frame()


@pytest.fixture(scope="session")
def synth_dup(synth):
    """Sintético con duplicados exactos de predictores (300 filas repetidas)."""
    import pandas as pd
    return pd.concat([synth, synth.iloc[:300]], ignore_index=True)
