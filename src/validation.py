"""Auditoría de integridad de los CSV crudos. Reporta; nunca corrige en silencio."""
from __future__ import annotations

import csv
import io

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import (CATEGORICAL, EXPECTED_COLUMNS, FAMILY, ID_COL, LABEL, NUMERIC, PREDICTORS, ROOT,
                   build_manifest, log, predictor_hash, raw_path, read_csv, write_json)

# Nombres del diccionario (versión completa) que cambian en las particiones.
RENAMED = {"smeansz": "smean", "dmeansz": "dmean", "res_bdy_len": "response_body_len",
           "sintpkt": "sinpkt", "dintpkt": "dinpkt"}


def _file_checks(path) -> dict:
    raw = path.read_bytes()[:20000]
    first = raw.decode("utf-8-sig", errors="replace").splitlines()[0]
    header = next(csv.reader(io.StringIO(first)))
    return {
        "bom_utf8": raw.startswith(b"\xef\xbb\xbf"),
        "separador": csv.Sniffer().sniff(first).delimiter,
        "n_columnas_cabecera": len(header),
        "columnas_repetidas": sorted({c for c in header if header.count(c) > 1}),
    }


def _split_audit(df: pd.DataFrame) -> dict:
    num = df[[c for c in NUMERIC if c in df.columns]]
    non_numeric = [c for c in num.columns if not pd.api.types.is_numeric_dtype(num[c])]
    h = predictor_hash(df)
    by_hash = df.assign(_h=h).groupby("_h")
    normal_mask = df[FAMILY].astype(str).str.strip().eq("Normal")
    return {
        "filas": len(df), "columnas": df.shape[1],
        "columnas_faltantes": sorted(set(EXPECTED_COLUMNS) - set(df.columns)),
        "columnas_extra": sorted(set(df.columns) - set(EXPECTED_COLUMNS)),
        "tipos": df.dtypes.astype(str).value_counts().to_dict(),
        "numericas_con_tipo_no_numerico": non_numeric,
        "valores_faltantes": int(df.isna().sum().sum()),
        "infinitos": int(np.isinf(num.select_dtypes("number")).sum().sum()),
        "negativos_por_columna": {c: int((num[c] < 0).sum()) for c in num if (num[c] < 0).any()},
        "ttl_fuera_de_0_255": int(((df[["sttl", "dttl"]] > 255) | (df[["sttl", "dttl"]] < 0)).sum().sum()),
        "id_unico": bool(df[ID_COL].is_unique),
        "valores_label": sorted(df[LABEL].unique().tolist()),
        "balance_label": df[LABEL].value_counts().sort_index().to_dict(),
        "proporcion_ataque": float(df[LABEL].mean()),
        "familias": df[FAMILY].value_counts().to_dict(),
        "familias_con_espacios": [c for c in df[FAMILY].unique() if c != str(c).strip()],
        "conflictos_label_vs_attack_cat": int(((df[LABEL] == 0) != normal_mask).sum()),
        "cardinalidad_categoricas": {c: int(df[c].nunique()) for c in CATEGORICAL},
        # '-' en service: el diccionario lo define como «servicio poco usado», es categoría válida.
        "service_guion": int((df["service"] == "-").sum()),
        "guion_en_otras_categoricas": {c: int((df[c] == "-").sum()) for c in ("proto", "state")},
        "valores_indicadoras": {c: df[c].value_counts().sort_index().to_dict()
                                for c in ("is_ftp_login", "is_sm_ips_ports")},
        # id ordenado por clase: usarlo como predictor sería una fuga.
        "auc_de_id_como_predictor": float(roc_auc_score(df[LABEL], df[ID_COL])),
        "duplicados": {
            "filas_con_predictores_repetidos": int(pd.Series(h).duplicated().sum()),
            "grupos_unicos": int(by_hash.ngroups),
            "grupos_con_conflicto_de_label": int((by_hash[LABEL].nunique() > 1).sum()),
            "grupos_con_conflicto_de_familia": int((by_hash[FAMILY].nunique() > 1).sum()),
        },
    }


def _dictionary_check(cfg: dict) -> dict:
    path = ROOT / cfg["data"]["raw_dir"] / cfg["data"]["dictionary_file"]
    if not path.exists():
        return {"estado": "diccionario ausente"}
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="latin-1"))))[1:]
    names = [r[1].strip().lower().replace(" ", "") for r in rows if len(r) > 1]
    mapped = {RENAMED.get(n, n) for n in names}
    return {
        "variables_en_diccionario": len(names),
        "en_diccionario_pero_no_en_particiones": sorted(mapped - set(EXPECTED_COLUMNS)),
        "en_particiones_pero_no_en_diccionario": sorted(set(EXPECTED_COLUMNS) - mapped),
        "renombradas_diccionario_a_particion": RENAMED,
        "nota": "El diccionario describe la versión completa (49 variables); las particiones "
                "omiten IP, puertos y marcas de tiempo, y añaden id y rate.",
    }


def run_audit(cfg: dict) -> dict:
    manifest = build_manifest(cfg)
    write_json(ROOT / "results" / "data_manifest.json", manifest)
    dfs = {s: read_csv(raw_path(cfg, s)) for s in ("train", "test")}
    report = {"archivos": {s: _file_checks(raw_path(cfg, s)) for s in dfs},
              "particiones": {s: _split_audit(df) for s, df in dfs.items()},
              "diccionario": _dictionary_check(cfg)}
    tr, te = dfs["train"], dfs["test"]
    h_tr, h_te = predictor_hash(tr), predictor_hash(te)
    overlap = np.isin(h_te, h_tr)
    labels_tr = tr.assign(_h=h_tr).groupby("_h")[LABEL].agg(["min", "max"])
    te_ov = te.loc[overlap, [LABEL]].assign(_h=h_te[overlap]).join(labels_tr, on="_h")
    report["entre_particiones"] = {
        "mismas_columnas": list(tr.columns) == list(te.columns),
        "filas_esperadas_fuente_oficial": cfg["data"]["expected_rows"],
        "filas_coinciden_con_fuente": {s: len(dfs[s]) == cfg["data"]["expected_rows"][s] for s in dfs},
        "filas_test_con_predictores_en_train": int(overlap.sum()),
        "proporcion_test_con_coincidencia": float(overlap.mean()),
        "coincidencias_que_son_ataque": int(te.loc[overlap, LABEL].sum()),
        "coincidencias_con_label_distinto_en_train": int(
            ((te_ov[LABEL] != te_ov["min"]) | (te_ov[LABEL] != te_ov["max"])).sum()),
        "categorias_solo_en_test": {c: sorted(set(te[c]) - set(tr[c])) for c in CATEGORICAL},
    }
    report["esquema_predictores"] = {"n": len(PREDICTORS), "numericas": len(NUMERIC),
                                     "categoricas": CATEGORICAL,
                                     "excluidas": [ID_COL, LABEL, FAMILY]}
    write_json(ROOT / "results" / "audit.json", report)
    _write_markdown(report, manifest)
    log.info("Auditoría escrita en results/audit.json y results/audit.md")
    return report


def _write_markdown(r: dict, manifest: dict) -> None:
    L = ["# Auditoría de datos (generada por `--stage audit`)", ""]
    L += ["| Archivo | Filas | Columnas | Bytes | SHA-256 |", "|---|---|---|---|---|"]
    for key, f in manifest["archivos"].items():
        L.append(f"| {f['archivo']} | {f.get('filas', '—')} | {f.get('columnas', '—')} | "
                 f"{f.get('bytes', '—')} | `{f.get('sha256', 'ausente')}` |")
    for split, a in r["particiones"].items():
        d = a["duplicados"]
        L += ["", f"## Partición {split}", "",
              f"- Filas: {a['filas']}; faltantes: {a['valores_faltantes']}; infinitos: {a['infinitos']}; "
              f"negativos: {a['negativos_por_columna'] or 'ninguno'}.",
              f"- Balance `label`: {a['balance_label']} (proporción de ataque {a['proporcion_ataque']:.4f}).",
              f"- Familias: {a['familias']}.",
              f"- Conflictos `label` vs `attack_cat`: {a['conflictos_label_vs_attack_cat']}.",
              f"- Cardinalidad categóricas: {a['cardinalidad_categoricas']}; `service == '-'`: {a['service_guion']} "
              "(categoría válida según el diccionario, no faltante).",
              f"- Indicadoras: {a['valores_indicadoras']}.",
              f"- AUC de `id` como predictor de `label`: {a['auc_de_id_como_predictor']:.4f} (por eso se excluye).",
              f"- Duplicados de predictores: {d['filas_con_predictores_repetidos']} filas repetidas, "
              f"{d['grupos_unicos']} grupos únicos, {d['grupos_con_conflicto_de_label']} grupos con conflicto de "
              f"`label`, {d['grupos_con_conflicto_de_familia']} con conflicto de familia."]
    e = r["entre_particiones"]
    L += ["", "## Entre particiones", "",
          f"- Filas de test cuyos predictores aparecen en train: {e['filas_test_con_predictores_en_train']} "
          f"({e['proporcion_test_con_coincidencia']:.2%}); de ellas {e['coincidencias_que_son_ataque']} son ataque "
          f"y {e['coincidencias_con_label_distinto_en_train']} tienen en train alguna etiqueta distinta.",
          f"- Categorías solo presentes en test: {e['categorias_solo_en_test']}.",
          f"- Conteos coinciden con la fuente oficial: {e['filas_coinciden_con_fuente']}.",
          "", "## Diccionario", "", f"- {r['diccionario']}"]
    (ROOT / "results" / "audit.md").write_text("\n".join(L) + "\n", encoding="utf-8")
