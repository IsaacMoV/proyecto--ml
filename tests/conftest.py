"""Fixtures de prueba. TODOS LOS DATOS AQUÍ SON SINTÉTICOS: no son UNSW-NB15 ni resultados reales.

Marca de trazabilidad: los registros sintéticos llevan `id` negativo, algo imposible en los datos reales.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import CATEGORICAL, EXPECTED_COLUMNS, FAMILY, ID_COL, LABEL, NUMERIC  # noqa: E402


def synthetic_frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Tabla artificial con el esquema de las particiones y una señal fácil (solo para pruebas)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.65).astype(int)
    df = pd.DataFrame({c: rng.gamma(2.0, 50.0, n) for c in NUMERIC})
    df["sttl"] = np.where(y == 1, 254, 31) + rng.integers(0, 2, n)      # señal
    df["sbytes"] = df["sbytes"] * np.where(y == 1, 1.0, 6.0)
    df["proto"] = rng.choice(["tcp", "udp", "arp"], n)
    df["service"] = rng.choice(["-", "dns", "http"], n)
    df["state"] = np.where(y == 1, rng.choice(["INT", "FIN"], n), rng.choice(["FIN", "CON"], n))
    for col in CATEGORICAL:
        df[col] = df[col].astype(object)
    df[FAMILY] = np.where(y == 1, rng.choice(["Generic", "Exploits", "DoS"], n), "Normal")
    df[FAMILY] = df[FAMILY].astype(object)
    df[LABEL] = y
    df[ID_COL] = -np.arange(1, n + 1)   # marca de dato sintético
    return df[EXPECTED_COLUMNS]


@pytest.fixture(scope="session")
def synth() -> pd.DataFrame:
    return synthetic_frame()


@pytest.fixture(scope="session")
def frozen_stub(synth) -> dict:
    return {"categorias_vistas": {c: sorted(synth[c].unique()) for c in CATEGORICAL}}
