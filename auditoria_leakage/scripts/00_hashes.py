#!/usr/bin/env python
"""Registro de evidencia: SHA-256 de modelos, frozen.json, particiones, configuración, resultados, datos y código.

    python auditoria_leakage/scripts/00_hashes.py antes      # escribe evidencia/hashes_antes.json (no sobrescribe)
    python auditoria_leakage/scripts/00_hashes.py despues    # escribe evidencia/hashes_despues.json y compara

Solo lee el proyecto; escribe únicamente dentro de auditoria_leakage/evidencia/.
"""
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "auditoria_leakage" / "evidencia"
SCOPE = ["artifacts", "results", "configs", "data", "reports", "src", "tests", "scripts", "docs", "entrega",
         "app.py", "proyecto_final.py", "README.md", "requirements.txt", "requirements-full.txt", "requirements-dev.txt"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot() -> dict:
    files = {}
    for item in SCOPE:
        p = ROOT / item
        paths = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file())
        for q in paths:
            if "__pycache__" in q.parts or q.name == ".DS_Store":
                continue
            st = q.stat()
            files[str(q.relative_to(ROOT))] = {"sha256": sha(q), "bytes": st.st_size,
                                               "mtime": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")}
    return {"generado": datetime.now(timezone.utc).isoformat(timespec="seconds"), "archivos": files}


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "antes":
        path = OUT / "hashes_antes.json"
        if path.exists():
            sys.exit("hashes_antes.json ya existe: no se sobrescribe la evidencia inicial.")
        path.write_text(json.dumps(snapshot(), indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{path.relative_to(ROOT)}: {len(json.loads(path.read_text())['archivos'])} archivos")
    elif mode == "despues":
        before = json.loads((OUT / "hashes_antes.json").read_text(encoding="utf-8"))["archivos"]
        snap = snapshot()
        (OUT / "hashes_despues.json").write_text(json.dumps(snap, indent=1, ensure_ascii=False), encoding="utf-8")
        after = snap["archivos"]
        changed = sorted(k for k in before if k in after and before[k]["sha256"] != after[k]["sha256"])
        removed, added = sorted(set(before) - set(after)), sorted(set(after) - set(before))
        lines = [f"Archivos antes: {len(before)}; después: {len(after)}",
                 f"Modificados: {len(changed)} {changed}", f"Eliminados: {len(removed)} {removed}",
                 f"Nuevos: {len(added)} {added}",
                 "RESULTADO: " + ("sin cambios en el proyecto" if not (changed or removed or added) else "HAY DIFERENCIAS")]
        (OUT / "comparacion_hashes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
    else:
        sys.exit(__doc__)
