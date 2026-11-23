"""Métricas binarias y multiclase, regla de umbral y bootstrap. Sin estado ni E/S."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)


def _div(a: float, b: float) -> float:
    """Cociente con denominador cero explícito: NaN (se reporta como N/A), nunca un cero inventado."""
    return float(a) / float(b) if b else float("nan")


def predict_at(score: np.ndarray, threshold: float) -> np.ndarray:
    """Regla única de clasificación para CLI, evaluación y app: ataque si score >= umbral."""
    return (np.asarray(score) >= threshold).astype(int)


def binary_metrics(y, score, threshold: float) -> dict:
    """Métricas con ataque (1) como clase positiva. AUC y AP usan el score continuo."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    pred = predict_at(score, threshold)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    out = {
        "n": len(y), "prevalencia_ataque": _div(tp + fn, len(y)), "umbral": float(threshold),
        "accuracy": _div(tp + tn, len(y)),
        "precision_ataque": _div(tp, tp + fp), "recall_ataque": _div(tp, tp + fn),
        "f1_ataque": _div(2 * tp, 2 * tp + fp + fn),
        "fpr": _div(fp, fp + tn), "especificidad": _div(tn, fp + tn),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        # Indefinidas si solo hay una clase real: se informan como NaN (N/A).
        "roc_auc": float(roc_auc_score(y, score)) if both else float("nan"),
        "average_precision": float(average_precision_score(y, score)) if both else float("nan"),
    }
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y, pred, average=avg, labels=[0, 1], zero_division=0)
        out.update({f"precision_{avg}": float(p), f"recall_{avg}": float(r), f"f1_{avg}": float(f)})
    return out


def choose_threshold(y, score) -> float:
    """Regla predefinida: máximo F1 de ataque; desempate por menor FPR y luego mayor umbral."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="stable")
    s, yy = score[order], y[order]
    tp, fp = np.cumsum(yy), np.cumsum(1 - yy)
    last = np.r_[s[1:] != s[:-1], True]          # último índice de cada score distinto
    tp, fp, thr = tp[last], fp[last], s[last]    # predicción = score >= thr
    f1 = 2 * tp / (2 * tp + fp + (y.sum() - tp))
    best = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))
    best = best[fp[best] == fp[best].min()]
    return float(thr[best].max())


def multiclass_metrics(y, pred, classes: list[str], proba=None) -> dict:
    """Métricas multiclase con orden de clases explícito; AUC OvR solo si hay probabilidades."""
    y, pred = np.asarray(y), np.asarray(pred)
    p, r, f, sup = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    out = {
        "accuracy": float((y == pred).mean()),
        "f1_macro": float(f1_score(y, pred, labels=classes, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, pred, labels=classes, average="weighted", zero_division=0)),
        "por_clase": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                          "soporte": int(sup[i])} for i, c in enumerate(classes)},
        "matriz_confusion": confusion_matrix(y, pred, labels=classes).tolist(), "clases": classes,
    }
    if proba is not None and set(classes) == set(np.unique(y)):
        for avg in ("macro", "weighted"):
            out[f"roc_auc_ovr_{avg}"] = float(
                roc_auc_score(y, proba, labels=classes, multi_class="ovr", average=avg))
    else:
        out["roc_auc_ovr_macro"] = out["roc_auc_ovr_weighted"] = float("nan")
        out["roc_auc_motivo_na"] = "sin probabilidades o con clases sin representación"
    return out


def paired_bootstrap(y, score_a, score_b, metric, n: int, seed: int) -> dict:
    """Bootstrap pareado por filas (asume observaciones independientes; ver limitaciones)."""
    rng = np.random.default_rng(seed)
    y, score_a, score_b = map(np.asarray, (y, score_a, score_b))
    a, b = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        a.append(metric(y[i], score_a[i]))
        b.append(metric(y[i], score_b[i]))
    a, b = np.array(a), np.array(b)
    q = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    return {"a_ic95": q(a), "b_ic95": q(b), "diferencia_media": float((a - b).mean()),
            "diferencia_ic95": q(a - b), "remuestras": n}
