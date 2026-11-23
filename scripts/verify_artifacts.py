#!/usr/bin/env python
"""Verifica la integridad de la ejecución final. Solo lee: no entrena, no regenera hashes, no escribe nada.

    python scripts/verify_artifacts.py

1. SHA-256 del campeón y de todos los modelos binarios y multiclase contra artifacts/final/frozen.json.
2. SHA-256 de frozen.json contra el que anotó la evaluación en results/evaluation_log.json.
3. Comportamiento: cada modelo binario vuelve a puntuar los registros de data/demo y se compara con los
   scores que la evaluación original guardó en results/predictions_test.csv.gz (requiere ese archivo).
Devuelve 1 si hay alguna discrepancia. Los modelos que no estén en esta copia se listan como ausentes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import PREDICTORS, sha256  # noqa: E402


def main() -> int:
    fz_path = ROOT / "artifacts" / "final" / "frozen.json"
    fz = json.loads(fz_path.read_text(encoding="utf-8"))
    items = [("campeón", fz["campeon_archivo"], fz["campeon_sha256"])]
    items += [(f"binario {k}", v["archivo"], v["sha256"]) for k, v in fz["modelos"].items()]
    items += [(f"multiclase {k}", v["archivo"], v["sha256"]) for k, v in (fz.get("multiclase") or {"modelos": {}})["modelos"].items()]
    bad = absent = 0
    for name, rel, expected in items:
        path = ROOT / rel
        state = "AUSENTE" if not path.exists() else "OK" if sha256(path) == expected else "DISTINTO"
        bad += state == "DISTINTO"
        absent += state == "AUSENTE"
        print(f"{state:8s} {name:20s} {rel:40s} {expected[:16]}…")
    print(f"Hashes: {len(items)} registrados, {len(items) - bad - absent} coinciden, {bad} distintos, {absent} ausentes.")

    log_path = ROOT / "results" / "evaluation_log.json"
    if log_path.exists():
        for entry in json.loads(log_path.read_text(encoding="utf-8")):
            same = entry["frozen_sha256"] == sha256(fz_path)
            bad += not same
            print(f"{'OK' if same else 'DISTINTO':8s} frozen.json frente al hash anotado por la evaluación del {entry['fecha']}")

    preds_path, demo_path = ROOT / "results" / "predictions_test.csv.gz", ROOT / "data" / "demo" / "demo_records.csv"
    if preds_path.exists() and demo_path.exists():
        import joblib
        import numpy as np
        import pandas as pd

        from src.inference import validate_frame
        from src.models import continuous_scores
        demo = pd.read_csv(demo_path).drop_duplicates("id_test")
        saved = pd.read_csv(preds_path).set_index("id").loc[demo["id_test"]]
        X = validate_frame(demo, fz)[0]
        assert list(X.columns) == PREDICTORS
        # Se puntúa en un lote de más de 8,192 consultas, como en la evaluación original (82,332): por debajo
        # de ese tamaño scikit-learn paraleliza k-NN de otra forma y desempata distinto los vecinos equidistantes,
        # lo que cambia el score de algunos registros sin que el modelo haya cambiado (ver D36).
        big = pd.concat([X] * -(-9000 // len(X)), ignore_index=True)
        for name, rel in [("campeón", fz["campeon_archivo"])] + [(k, v["archivo"]) for k, v in fz["modelos"].items()]:
            if not (ROOT / rel).exists():
                continue
            try:
                score = continuous_scores(joblib.load(ROOT / rel), big)[0][:len(X)]
            except ImportError as exc:      # XGBoost o LightGBM sin instalar: se dice, no se da por bueno
                print(f"SIN COMPROBAR scores de {name}: falta {exc.name} (requirements-full.txt)")
                continue
            col = f"score_{fz['campeon'] if name == 'campeón' else name}"
            # Se compara con la precisión con la que el modelo emite el score (XGBoost: float32).
            diff = float(np.abs(score - saved[col].to_numpy().astype(score.dtype)).max())
            ok = diff < 1e-9
            bad += not ok
            print(f"{'OK' if ok else 'DISTINTO':8s} scores de {name:8s} en {len(demo):,} registros frente a la evaluación original "
                  f"(diferencia máxima {diff:.1e})")
    else:
        print("Comparación de scores omitida: faltan results/predictions_test.csv.gz o los datos de demo en esta copia.")
    print("RESULTADO:", "sin discrepancias" if not bad else f"{bad} DISCREPANCIA(S): restaura desde el respaldo, no reentrenes")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
