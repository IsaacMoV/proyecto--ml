"""Registro extensible de clasificadores: estimador, preprocesador y espacio de búsqueda."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import make_preprocessor


@dataclass(frozen=True)
class Spec:
    label: str                    # nombre para tablas
    build: Callable               # seed -> estimador (siempre n_jobs=1: se paraleliza por folds)
    prep: str                     # 'scaled' | 'onehot' | 'native'
    space: dict                   # hiperparámetros a explorar (listas)
    tier: int = 2                 # 1 = modelo simple (lineal, NB, árbol); 2 = ensamble/red/vecinos
    core: bool = True             # False = extensión condicional
    class_weight: bool = False    # admite class_weight (experimento de desbalance)


CW = [None, "balanced"]
REGISTRY: dict[str, Spec] = {
    "dummy": Spec("Dummy (baseline)", lambda s: DummyClassifier(random_state=s), "onehot",
                  {"strategy": ["prior", "most_frequent"]}, tier=0),
    "logreg": Spec("Regresión logística", lambda s: LogisticRegression(max_iter=2000, random_state=s),
                   "scaled", {"C": [0.01, 0.1, 1, 10, 100], "class_weight": CW}, tier=1, class_weight=True),
    "sgd": Spec("SGD (log-loss)", lambda s: SGDClassifier(loss="log_loss", max_iter=2000, random_state=s),
                "scaled", {"alpha": [1e-6, 1e-5, 1e-4, 1e-3], "penalty": ["l2", "l1", "elasticnet"],
                           "class_weight": CW}, tier=1, class_weight=True),
    "linsvc": Spec("SVM lineal", lambda s: LinearSVC(max_iter=5000, random_state=s), "scaled",
                   {"C": [0.01, 0.1, 1, 10], "class_weight": CW}, tier=1, class_weight=True),
    "knn": Spec("k-NN", lambda s: KNeighborsClassifier(n_jobs=1), "scaled",
                {"n_neighbors": [3, 5, 11, 21, 41], "weights": ["uniform", "distance"], "p": [1, 2]}),
    "tree": Spec("Árbol de decisión", lambda s: DecisionTreeClassifier(random_state=s), "onehot",
                 {"max_depth": [5, 10, 15, 20, None], "min_samples_leaf": [1, 5, 20, 50],
                  "class_weight": CW}, tier=1, class_weight=True),
    "rf": Spec("Random Forest", lambda s: RandomForestClassifier(n_jobs=1, random_state=s), "onehot",
               {"n_estimators": [100, 200], "max_depth": [10, 20, None], "max_features": ["sqrt", 0.3, 0.5],
                "min_samples_leaf": [1, 2, 5], "class_weight": CW + ["balanced_subsample"]},
               class_weight=True),
    "et": Spec("Extra Trees", lambda s: ExtraTreesClassifier(n_jobs=1, random_state=s), "onehot",
               {"n_estimators": [100, 200], "max_depth": [10, 20, None], "max_features": ["sqrt", 0.3, 0.5],
                "min_samples_leaf": [1, 2, 5], "class_weight": CW + ["balanced_subsample"]},
               class_weight=True),
    "gnb": Spec("Naive Bayes gaussiano", lambda s: GaussianNB(), "scaled",
                {"var_smoothing": [1e-12, 1e-10, 1e-9, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1]}, tier=1),
    "ada": Spec("AdaBoost",
                lambda s: AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=s),
                                             random_state=s),
                "onehot", {"n_estimators": [50, 100, 200], "learning_rate": [0.1, 0.5, 1.0],
                           "estimator__max_depth": [1, 2, 3]}),
    "gb": Spec("Gradient Boosting", lambda s: GradientBoostingClassifier(random_state=s), "onehot",
               {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1, 0.2], "max_depth": [3, 5],
                "subsample": [0.7, 1.0]}),
    "hgb": Spec("HistGradientBoosting",
                lambda s: HistGradientBoostingClassifier(early_stopping=False, random_state=s), "native",
                {"learning_rate": [0.03, 0.1, 0.2], "max_iter": [100, 200, 400],
                 "max_leaf_nodes": [15, 31, 63], "l2_regularization": [0.0, 0.1, 1.0],
                 "class_weight": CW}, class_weight=True),
    "mlp": Spec("MLP",
                # early_stopping usa un 10 % interno del fold de entrenamiento (no agrupado por duplicados).
                lambda s: MLPClassifier(early_stopping=True, n_iter_no_change=5, max_iter=60, random_state=s),
                "scaled", {"hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
                           "alpha": [1e-5, 1e-4, 1e-3, 1e-2], "learning_rate_init": [1e-3, 3e-3, 1e-2]}),
    # --- Extensiones condicionales ---
    # SVC sin probability=True: AP y ROC usan decision_function.
    "svc_rbf": Spec("SVC RBF", lambda s: SVC(kernel="rbf", cache_size=500, random_state=s), "scaled",
                    {"C": [0.1, 1, 10], "gamma": ["scale", 0.01, 0.1], "class_weight": CW},
                    core=False, class_weight=True),
}

try:  # extensiones opcionales: no bloquean el núcleo si no están instaladas
    from xgboost import XGBClassifier
    REGISTRY["xgb"] = Spec(
        "XGBoost", lambda s: XGBClassifier(tree_method="hist", n_jobs=1, random_state=s, verbosity=0),
        "onehot", {"n_estimators": [200, 400], "learning_rate": [0.05, 0.1, 0.2], "max_depth": [4, 6, 8],
                   "subsample": [0.7, 1.0], "colsample_bytree": [0.7, 1.0]}, core=False)
except ImportError:
    pass
try:
    from lightgbm import LGBMClassifier
    REGISTRY["lgbm"] = Spec(
        "LightGBM", lambda s: LGBMClassifier(n_jobs=1, random_state=s, verbose=-1), "onehot",
        {"n_estimators": [200, 400], "learning_rate": [0.05, 0.1, 0.2], "num_leaves": [15, 31, 63],
         "subsample": [0.7, 1.0], "subsample_freq": [1], "colsample_bytree": [0.7, 1.0]}, core=False, class_weight=True)
except ImportError:
    pass


def build_pipeline(name: str, seed: int, params: dict | None = None, min_frequency: int = 20) -> Pipeline:
    spec = REGISTRY[name]
    pipe = Pipeline([("prep", make_preprocessor(spec.prep, min_frequency)), ("clf", spec.build(seed))])
    if params:
        pipe.set_params(**{f"clf__{k}": v for k, v in params.items()})
    return pipe


def sample_params(name: str, n: int, seed: int) -> list[dict]:
    """n configuraciones distintas del espacio (o todo el espacio si es menor), reproducibles."""
    space = REGISTRY[name].space
    n = min(n, len(ParameterGrid(space)))
    return list(ParameterSampler(space, n_iter=n, random_state=seed))


def continuous_scores(pipe, X) -> tuple[np.ndarray, str]:
    """Score continuo de la clase positiva (ataque = 1) y su naturaleza."""
    clf = pipe[-1]
    if hasattr(clf, "predict_proba"):
        idx = list(clf.classes_).index(1)
        return pipe.predict_proba(X)[:, idx], "probabilidad"
    return pipe.decision_function(X), "score"


def standard_threshold(kind: str) -> float:
    return 0.5 if kind == "probabilidad" else 0.0
