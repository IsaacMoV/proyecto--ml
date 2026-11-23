"""Carga de datos, esquema explícito de predictores, manifiesto y particiones reproducibles."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("sentinel")

ID_COL, LABEL, FAMILY = "id", "label", "attack_cat"
CATEGORICAL = ["proto", "service", "state"]
NUMERIC = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl", "sload", "dload",
    "sloss", "dloss", "sinpkt", "dinpkt", "sjit", "djit", "swin", "stcpb", "dtcpb", "dwin",
    "tcprtt", "synack", "ackdat", "smean", "dmean", "trans_depth", "response_body_len",
    "ct_srv_src", "ct_state_ttl", "ct_dst_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm",
    "ct_dst_src_ltm", "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd", "ct_src_ltm",
    "ct_srv_dst", "is_sm_ips_ports",
]
# Esquema de predictores permitidos, en el orden del archivo. id, label y attack_cat quedan fuera.
PREDICTORS = ["dur"] + CATEGORICAL + NUMERIC[1:]
EXPECTED_COLUMNS = [ID_COL] + PREDICTORS + [FAMILY, LABEL]
FORBIDDEN_IN_X = {ID_COL, LABEL, FAMILY}


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = {"seed", "data", "profiles", "validation_fraction"} - set(cfg)
    if missing:
        raise ValueError(f"Configuración incompleta en {path}: faltan {sorted(missing)}")
    return cfg


def setup_logging(log_dir: Path | None = None) -> None:
    """Consola + run.log. Las etapas de revisión rápida pasan su propio directorio para no tocar results/."""
    log_dir = log_dir or ROOT / "results"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_dir / "run.log", encoding="utf-8")],
    )
    for noisy in ("matplotlib", "fontTools", "fpdf"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def raw_path(cfg: dict, split: str) -> Path:
    path = ROOT / cfg["data"]["raw_dir"] / cfg["data"][f"{split}_file"]
    if not path.exists():
        raise FileNotFoundError(
            f"Falta {path.relative_to(ROOT)}. Descárgalo desde "
            "https://research.unsw.edu.au/projects/unsw-nb15-dataset y colócalo en data/raw/ "
            "(ver docs/DATA_SOURCE.md)."
        )
    return path


def read_csv(path: Path) -> pd.DataFrame:
    """Lee un CSV de UNSW-NB15 (UTF-8 con BOM) dejando las categóricas como texto (object)."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    for col in [c for c in CATEGORICAL + [FAMILY] if c in df.columns]:
        df[col] = df[col].astype(object)
    return df


def load_split(cfg: dict, split: str) -> pd.DataFrame:
    df = read_csv(raw_path(cfg, split))
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            f"El esquema de {split} no coincide con el esperado. "
            f"Faltan: {sorted(set(EXPECTED_COLUMNS) - set(df.columns))}; "
            f"sobran: {sorted(set(df.columns) - set(EXPECTED_COLUMNS))}. Ejecuta --stage audit."
        )
    return df


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def predictor_hash(df: pd.DataFrame) -> np.ndarray:
    """Hash por fila de los predictores: filas con mismos predictores comparten grupo."""
    return pd.util.hash_pandas_object(df[PREDICTORS], index=False).to_numpy()


def approx_predictor_hash(df: pd.DataFrame, sig: int = 1) -> np.ndarray:
    """Hash de predictores con las 39 numéricas redondeadas a `sig` cifras significativas y las 3 categóricas exactas.

    Criterio exploratorio de «coincidencia aproximada»: puede agrupar flujos distintos (p. ej. sttl 254 y 252 → 300).
    Filas idénticas dan siempre el mismo hash, así que toda coincidencia exacta es también aproximada.
    """
    x = df[NUMERIC].to_numpy(dtype=float)
    mag = np.floor(np.log10(np.abs(np.where(x == 0, 1.0, x))))   # 0 se queda en 0 (todas las numéricas son >= 0)
    scale = np.power(10.0, mag - (sig - 1))
    out = pd.DataFrame(np.round(x / scale) * scale, columns=NUMERIC)   # np.round: mitad al par
    for col in CATEGORICAL:
        out[col] = df[col].to_numpy()
    return pd.util.hash_pandas_object(out, index=False).to_numpy()


def build_manifest(cfg: dict) -> dict:
    files = {}
    for key in ("train", "test", "dictionary"):
        path = ROOT / cfg["data"]["raw_dir"] / cfg["data"][f"{key}_file"]
        if not path.exists():
            files[key] = {"archivo": path.name, "estado": "ausente"}
            continue
        st = path.stat()
        entry = {
            "archivo": path.name, "bytes": st.st_size, "sha256": sha256(path),
            # Fecha de obtención disponible: la de creación/modificación del archivo local.
            "fecha_archivo_local": datetime.fromtimestamp(
                getattr(st, "st_birthtime", st.st_mtime), timezone.utc).isoformat(timespec="seconds"),
        }
        if key != "dictionary":
            df = read_csv(path)
            entry.update(filas=len(df), columnas=df.shape[1],
                         esquema={c: str(t) for c, t in df.dtypes.items()})
        files[key] = entry
    return {
        "fuente": "https://research.unsw.edu.au/projects/unsw-nb15-dataset",
        "generado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "predictores": PREDICTORS, "n_predictores": len(PREDICTORS),
        "excluidas_de_X": sorted(FORBIDDEN_IN_X), "archivos": files,
    }


def get_splits(cfg: dict, train: pd.DataFrame) -> dict[str, np.ndarray]:
    """Partición desarrollo/validación (80/20) estratificada por familia y agrupada por duplicados.

    Los índices son posiciones de fila del CSV training y se persisten junto al hash del archivo.
    """
    path = ROOT / "artifacts" / "splits.npz"
    digest = sha256(raw_path(cfg, "train"))
    vf = cfg["validation_fraction"]
    n_splits = round(1 / vf)
    if path.exists():
        saved = np.load(path, allow_pickle=False)
        dev, val = saved["dev"], saved["val"]
        problems = []
        if str(saved["train_sha256"]) != digest:
            problems.append("el CSV de entrenamiento no es el mismo")
        if int(saved["seed"]) != cfg["seed"]:
            problems.append(f"semilla guardada {int(saved['seed'])}, configurada {cfg['seed']}")
        # Las particiones nuevas registran validation_fraction. Las anteriores no lo guardaron: en ellas
        # solo se contrasta el tamaño observado de la validación, sin reescribir el archivo.
        if "validation_fraction" in saved.files and float(saved["validation_fraction"]) != vf:
            problems.append(f"validation_fraction guardada {float(saved['validation_fraction'])}, configurada {vf}")
        observed = len(val) / (len(dev) + len(val))
        if abs(observed - 1 / n_splits) > 0.02:
            problems.append(f"la validación guardada es el {observed:.1%} de las filas, no ~{1 / n_splits:.0%}")
        if problems:
            # Regenerar en silencio dejaría sin sustento los modelos y umbrales ya congelados con esta partición.
            raise RuntimeError(
                f"artifacts/splits.npz no corresponde a los datos o la configuración actuales ({'; '.join(problems)}). "
                "No se sobrescribe: restaura el CSV o la configuración originales, o mueve splits.npz a otra carpeta "
                "si de verdad quieres generar una partición nueva.")
        return {"dev": dev, "val": val}
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=cfg["seed"])
    dev, val = next(sgkf.split(train, train[FAMILY], predictor_hash(train)))
    path.parent.mkdir(exist_ok=True)
    np.savez(path, dev=dev, val=val, train_sha256=digest, seed=cfg["seed"], validation_fraction=vf)
    return {"dev": dev, "val": val}


def make_folds(df: pd.DataFrame, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Folds estratificados por familia; las filas con predictores idénticos nunca cruzan folds."""
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(sgkf.split(df, df[FAMILY], predictor_hash(df)))


def partition_hash(df: pd.DataFrame, folds) -> str:
    """Huella de la muestra (ids del CSV) y de la asignación de folds; forma parte de la clave de caché."""
    h = hashlib.sha256(df[ID_COL].to_numpy(dtype=np.int64).tobytes())
    for _, te in folds:
        h.update(np.asarray(te, dtype=np.int64).tobytes())
    return h.hexdigest()


def dev_data(cfg: dict, profile: str, n_folds: int | None = None, out_dir: Path | None = None):
    """Datos de desarrollo del perfil (muestra fija si aplica) y folds comunes a todos los modelos."""
    n_folds = n_folds or cfg["profiles"][profile]["folds"]
    tag = f"{profile}_{n_folds}f"
    train = load_split(cfg, "train")
    idx = get_splits(cfg, train)["dev"]
    n = cfg["profiles"][profile].get("sample_rows")
    if n and n < len(idx):
        idx, _ = train_test_split(idx, train_size=n, stratify=train[FAMILY].iloc[idx],
                                  random_state=cfg["seed"])
        idx = np.sort(idx)
    df = train.iloc[idx].reset_index(drop=True)
    folds = make_folds(df, n_folds, cfg["seed"])
    fold_id = np.empty(len(df), dtype=np.int8)
    for k, (_, te) in enumerate(folds):
        fold_id[te] = k
    np.savez((out_dir or ROOT / "artifacts") / f"folds_{tag}.npz", train_row=idx, fold=fold_id)
    return df, folds


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_jsonable), encoding="utf-8")


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
