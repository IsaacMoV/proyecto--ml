#!/usr/bin/env python
"""Cronología de búsqueda, congelación y evaluación a partir de marcas de tiempo guardadas. Solo lee.

    python auditoria_leakage/scripts/05_cronologia.py

Fuentes: columna `timestamp` de las tablas de búsqueda (UTC), `congelado` de frozen.json, evaluation_log.json,
results/run.log (hora local, sin fecha) y fechas de modificación de archivos (hora local). Las fechas de modificación
se pueden alterar al copiar o reescribir un archivo: son indicio, no prueba.
"""
from __future__ import annotations

import json
import re
from datetime import datetime

import pandas as pd

from _comun import ROOT, Chequeos, frozen, guardar

C = Chequeos()
fz = frozen()
t_freeze = pd.Timestamp(fz["congelado"])
log = json.loads((ROOT / "results" / "evaluation_log.json").read_text(encoding="utf-8"))
t_eval = pd.Timestamp(log[0]["fecha"])
res = {"congelado_utc": str(t_freeze), "evaluaciones_en_test": log, "busquedas": {}}

for name in ("search_binary_pilot", "search_binary_benchmark", "search_binary_final", "search_multiclass_final"):
    s = pd.read_csv(ROOT / "results" / f"{name}.csv")
    ts = pd.to_datetime(s["timestamp"])
    res["busquedas"][name] = {"filas": len(s), "primera_utc": str(ts.min()), "ultima_utc": str(ts.max()),
                              "posteriores_a_congelar": int((ts > t_freeze).sum()), "posteriores_a_evaluar": int((ts > t_eval).sum())}
C.ok("Toda la búsqueda multiclase es anterior a la congelación", res["busquedas"]["search_multiclass_final"]["posteriores_a_congelar"] == 0)
C.ok("La búsqueda binaria final tiene exactamente 1 fila posterior a la congelación (k-NN, declarada)",
     res["busquedas"]["search_binary_final"]["posteriores_a_congelar"] == 1)
C.ok("La congelación es anterior a la única evaluación en test", t_freeze < t_eval and len(log) == 1 and log[0]["evaluaciones_previas"] == 0,
     f"congelado {t_freeze}; evaluado {t_eval}")

def mtime(rel):
    p = ROOT / rel
    return datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds") if p.exists() else "ausente"

files = ["artifacts/splits.npz", "artifacts/folds_final_5f.npz", "artifacts/folds_final_3f.npz", "results/audit.json", "results/eda_notes.json",
         "results/selection_final.csv", "results/imbalance_final.csv", "results/predictions_val_final.csv.gz",
         "results/permutation_importance_final.csv", "artifacts/final/champion.joblib", "artifacts/final/frozen.json",
         "results/metrics_final.csv", "results/predictions_test.csv.gz", "results/evaluation_log.json", "data/demo/demo_records.csv",
         "results/search_binary_final.csv", "results/search_binary_final_status.json", "results/curves_test.csv",
         "src/preprocessing.py", "src/evaluation.py", "src/validation.py", "src/models.py", "src/data.py", "src/experiments.py",
         "src/inference.py", "src/reporting.py", "configs/default.yaml"]
res["fechas_de_modificacion_hora_local"] = {f: mtime(f) for f in files}
t_eval_local = t_eval.tz_convert("America/Mexico_City").tz_localize(None)
res["evaluacion_hora_local_supuesta_UTC-6"] = str(t_eval_local)
res["modificados_despues_de_evaluar_test"] = sorted(f for f, m in res["fechas_de_modificacion_hora_local"].items()
                                                    if m != "ausente" and pd.Timestamp(m) > t_eval_local)
res["codigo_sin_cambios_desde_antes_de_la_busqueda_final"] = [f for f in ("src/preprocessing.py", "src/evaluation.py", "src/validation.py")
                                                             if pd.Timestamp(mtime(f)) < pd.Timestamp("2026-11-15T21:00:49")]
keep = re.compile(r"Auditoría escrita|Búsqueda |Protocolo congelado|EDA:|evaluado |Evaluación final|Datos de demo|Interrumpido|Ya existe|Ya hay|"
                  r"No hay protocolo|presupuesto agotado|desbalance|selección ")
res["run_log_eventos"] = [l.replace(str(ROOT), "<proyecto>")[:200] for l in (ROOT / "results" / "run.log").read_text(encoding="utf-8").splitlines()
                          if keep.search(l)]
res["congelaciones_de_final_en_run_log"] = sum("artifacts/final/frozen.json. Campeón" in l for l in res["run_log_eventos"])
res["evaluaciones_completadas_en_run_log"] = sum("Evaluación final escrita" in l for l in res["run_log_eventos"])
C.ok("run.log: una sola congelación de «final» y una sola evaluación completada",
     res["congelaciones_de_final_en_run_log"] == 1 and res["evaluaciones_completadas_en_run_log"] == 1)
res["comprobaciones"] = C.filas
guardar("05_cronologia.json", res)
print(json.dumps({k: res[k] for k in ("busquedas", "modificados_despues_de_evaluar_test", "codigo_sin_cambios_desde_antes_de_la_busqueda_final")}, indent=1, ensure_ascii=False))
raise SystemExit(C.salir())
