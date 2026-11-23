"""Utilidades compartidas por los scripts de la auditoría. Solo leen el proyecto; escriben en auditoria_leakage/evidencia/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "auditoria_leakage" / "evidencia"
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from src.data import load_config, load_split  # noqa: E402


def datos():
    cfg = load_config()
    return cfg, load_split(cfg, "train"), load_split(cfg, "test")


def splits():
    sp = np.load(ROOT / "artifacts" / "splits.npz", allow_pickle=False)
    return sp["dev"], sp["val"]


def frozen() -> dict:
    return json.loads((ROOT / "artifacts" / "final" / "frozen.json").read_text(encoding="utf-8"))


def _js(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.ndarray, set, tuple)):
        return list(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def guardar(nombre: str, obj: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / nombre).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_js), encoding="utf-8")
    print(f"-> auditoria_leakage/evidencia/{nombre}")


class Chequeos:
    """Acumula comprobaciones con veredicto; el script termina con código 1 si alguna falla."""

    def __init__(self):
        self.filas = []

    def ok(self, nombre: str, condicion, detalle="") -> bool:
        condicion = bool(condicion)
        self.filas.append({"control": nombre, "pasa": condicion, "detalle": str(detalle)})
        print(f"[{'OK ' if condicion else 'FALLA'}] {nombre}" + (f" — {detalle}" if detalle != "" else ""))
        return condicion

    def salir(self) -> int:
        malos = [f for f in self.filas if not f["pasa"]]
        print(f"\n{len(self.filas) - len(malos)} de {len(self.filas)} comprobaciones pasan.")
        return 1 if malos else 0
