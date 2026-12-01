#!/usr/bin/env python
"""Empaqueta la entrega académica en entrega/sentinel_entrega.zip. No publica ni sube nada.

    python scripts/package_submission.py            # incluye los CSV de data/raw
    python scripts/package_submission.py --sin-datos   # escribe entrega/sentinel_entrega_sin_datos.zip
"""
from __future__ import annotations

import argparse
import unicodedata
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["proyecto_final.py", "app.py", "requirements.txt", "requirements-full.txt", "requirements-dev.txt",
           "README.md", ".gitignore",
           ".streamlit/config.toml", "configs", "src", "tests", "scripts", "docs", "reports", "results", "presentacion",
           "data/demo", "artifacts/splits.npz", "artifacts/final/frozen.json", "artifacts/final/champion.joblib"]
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", ".venv", ".git", ".DS_Store", ".claude"}
# El enunciado del curso vive en docs/ como referencia local; no forma parte de la entrega.
EXCLUDE_NAMES = {"secrets.toml", ".env", "run.log", "CLAUDE.md", "Proyecto Final - Aprendizaje Automático.pdf"}
# Los tres entregables de la consigna: código (.py + requirements), reporte en PDF y diapositivas.
REQUIRED = ["proyecto_final.py", "requirements.txt", "reports/reporte_tecnico.pdf", "presentacion/Sentinel_presentacion.pptx"]
# Lo que el ZIP debe contener para que la revisión rápida, la app y la lectura de resultados funcionen.
MUST_CONTAIN = [
    "proyecto_final.py", "app.py", "requirements.txt", "requirements-full.txt", "requirements-dev.txt", "README.md",
    "configs/default.yaml", "src/inference.py", "src/experiments.py",
    "data/demo/demo_records.csv", "data/demo/demo_records.json",                       # datos de demo
    "artifacts/final/champion.joblib", "artifacts/final/frozen.json", "artifacts/splits.npz",   # modelo y metadatos
    "results/metrics_final.csv", "results/search_binary_final.csv", "results/evaluation_log.json",
    "results/data_manifest.json", "results/audit.json",                                # resultados
    "results/sensibilidad_coincidencias.csv", "results/sensibilidad_coincidencias.json",   # sensibilidad (lee report)
    "reports/reporte_tecnico.pdf", "reports/reporte_tecnico.md",                       # reporte
    "presentacion/Sentinel_presentacion.pptx",                                         # presentación oral
    "tests/test_core.py", "tests/test_app.py", "tests/test_review.py", "tests/test_sensitivity.py",   # pruebas
    "docs/STATUS.md", "docs/DECISIONS.md", "docs/EXPERIMENT_PROTOCOL.md", "docs/DATA_SOURCE.md",
    "docs/DEPLOYMENT.md", "docs/DEMO_SCRIPT.md", "docs/DEFENSA_ORAL.md",               # documentación
]
FORBIDDEN_PARTS = {".venv", ".git", ".env", "secrets.toml", "__pycache__", "CLAUDE.md", "revision"}


def verify(zip_path: Path, with_data: bool) -> list[str]:
    """Problemas encontrados al inspeccionar el ZIP ya escrito (lista vacía = correcto)."""
    with zipfile.ZipFile(zip_path) as zf:
        names = {n.removeprefix("sentinel/") for n in zf.namelist()}
        bad = zf.testzip()
    need = MUST_CONTAIN + (["data/raw/UNSW_NB15_training-set.csv", "data/raw/UNSW_NB15_testing-set.csv"] if with_data else [])
    problems = [f"falta {n}" for n in need if n not in names]
    problems += [f"no debería incluirse {n}" for n in sorted(names) if FORBIDDEN_PARTS & set(Path(n).parts)]
    return problems + ([f"entrada dañada: {bad}"] if bad else [])


def wanted(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    if EXCLUDE_PARTS & set(rel.parts) or unicodedata.normalize("NFC", path.name) in EXCLUDE_NAMES or path.suffix == ".pyc":
        return False
    name = path.name
    return not (name.endswith("_console.log") or "smoke" in name or "pilot" in name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sin-datos", action="store_true", help="no incluir los CSV de data/raw")
    args = parser.parse_args()
    missing = [r for r in REQUIRED if not (ROOT / r).exists()]
    if missing:
        print(f"Faltan entregables obligatorios: {missing}")
        return 1
    items = list(INCLUDE) + ([] if args.sin_datos else ["data/raw"])
    files = []
    for item in items:
        path = ROOT / item
        if path.is_dir():
            files += [p for p in sorted(path.rglob("*")) if p.is_file() and wanted(p)]
        elif path.exists() and wanted(path):
            files.append(path)
        else:
            print(f"Aviso: no existe {item}; se omite.")
    out = ROOT / "entrega" / ("sentinel_entrega_sin_datos.zip" if args.sin_datos else "sentinel_entrega.zip")
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in files:
            zf.write(f, Path("sentinel") / f.relative_to(ROOT))
    print(f"{out.relative_to(ROOT)}: {len(files)} archivos, {out.stat().st_size / 1e6:.1f} MB")
    problems = verify(out, with_data=not args.sin_datos)
    for problem in problems:
        print(f"PROBLEMA: {problem}")
    if not problems:
        print("Verificado: datos de demo, modelo, metadatos, resultados, reporte, pruebas y documentación presentes; "
              "sin entornos, secretos ni cachés.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
