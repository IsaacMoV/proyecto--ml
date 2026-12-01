#!/usr/bin/env python
"""Sentinel: detección de intrusiones con UNSW-NB15 (proyecto final de Aprendizaje de Máquina).

Punto de entrada único. Cada etapa lee y escribe en disco, así que pueden ejecutarse por separado.

Revisión rápida (no reentrena ni modifica el modelo final; escribe solo en revision/):

    python proyecto_final.py --stage demo      # campeón congelado sobre registros reales de data/demo
    python proyecto_final.py --stage quick     # comparación de 3 modelos sobre ~5,000 filas de entrenamiento

Reproducción completa (requiere requirements-full.txt; una ejecución congelada no se sobrescribe: ver --run-id):

    python proyecto_final.py --stage audit
    python proyecto_final.py --stage eda
    python proyecto_final.py --stage benchmark --profile smoke
    python proyecto_final.py --stage benchmark --profile benchmark
    python proyecto_final.py --stage tune --profile final
    python proyecto_final.py --stage freeze
    python proyecto_final.py --stage evaluate
    python proyecto_final.py --stage sensitivity   # test con y sin coincidencias de predictores (solo lee)
    python proyecto_final.py --stage report        # lee la tabla de sensibilidad ya guardada
"""
from __future__ import annotations

import argparse
import os
import random
import re
import sys

import numpy as np

from src.data import ROOT, load_config, log, setup_logging

STAGES = ["demo", "quick", "audit", "eda", "benchmark", "tune", "freeze", "evaluate", "sensitivity", "report"]
REVIEW_STAGES = ("demo", "quick")   # escriben solo en revision/<etapa>/


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--profile",
                        help="smoke | pilot | benchmark | final. benchmark: por defecto «benchmark»; tune/freeze: por defecto «final»")
    parser.add_argument("--models", help="lista separada por comas para limitar la búsqueda")
    parser.add_argument("--config", help="ruta a un YAML alternativo (por defecto configs/default.yaml)")
    parser.add_argument("--run-id", help="identificador de una ejecución nueva de benchmark/tune/freeze: escribe en "
                                         "artifacts/<perfil>-<id>/ y results/*_<perfil>-<id>.* sin tocar las existentes")
    args = parser.parse_args(argv)

    setup_logging(ROOT / "revision" / args.stage if args.stage in REVIEW_STAGES else None)
    cfg = load_config(args.config)
    # Semillas globales. Los estimadores reciben además random_state explícito.
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    os.environ.setdefault("PYTHONHASHSEED", str(cfg["seed"]))
    only = args.models.split(",") if args.models else None
    if args.profile and args.profile not in cfg["profiles"]:
        parser.error(f"perfil desconocido: {args.profile} (disponibles: {', '.join(cfg['profiles'])})")
    profile = args.profile or ("benchmark" if args.stage == "benchmark" else "final")
    if args.run_id:
        if args.stage not in ("benchmark", "tune", "freeze") or not re.fullmatch(r"[A-Za-z0-9_]+", args.run_id):
            parser.error("--run-id solo aplica a benchmark, tune y freeze, y admite letras, números y guion bajo")
        # La ejecución nueva hereda la configuración del perfil y lleva su propio nombre en todos los archivos.
        # No es «final»: `evaluate` solo evalúa la ejecución final congelada. Es una salvaguarda contra evaluar por
        # accidente y contra elegir entre ejecuciones mirando el test. Repetir `evaluate` sobre lo ya congelado
        # para reproducir su resultado sigue permitido y no es una fuga: no se decide nada con él.
        cfg["profiles"][f"{profile}-{args.run_id}"] = cfg["profiles"][profile]
        profile = f"{profile}-{args.run_id}"

    try:
        if args.stage == "demo":
            from src.inference import run_demo
            run_demo()
        elif args.stage == "quick":
            from src.experiments import run_quick
            run_quick(cfg, only)
        elif args.stage == "audit":
            from src.validation import run_audit
            run_audit(cfg)
        elif args.stage == "eda":
            from src.reporting import run_eda
            run_eda(cfg)
        elif args.stage == "benchmark":
            from src.experiments import run_search
            run_search(cfg, profile, "binary", only)
        elif args.stage == "tune":
            from src.experiments import run_ablations, run_search
            run_search(cfg, profile, "binary", only)
            run_ablations(cfg, profile)
            run_search(cfg, profile, "multiclass", only)
        elif args.stage == "freeze":
            from src.experiments import freeze
            freeze(cfg, profile)
        elif args.stage == "evaluate":
            from src.experiments import evaluate
            evaluate(cfg)
        elif args.stage == "sensitivity":
            from src.experiments import run_sensitivity
            run_sensitivity(cfg)
        elif args.stage == "report":
            from src.reporting import run_report
            run_report(cfg)
    except KeyboardInterrupt:
        log.warning("Interrumpido. Las configuraciones ya evaluadas quedaron guardadas; "
                    "repite el mismo comando para reanudar.")
        return 130
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        log.error("%s", exc)
        return 1
    except ImportError as exc:   # con requirements.txt solo están las dependencias de demo, quick y la app
        log.error("Falta una dependencia (%s). Esta etapa necesita `pip install -r requirements-full.txt`.", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
