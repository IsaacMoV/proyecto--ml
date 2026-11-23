"""Corrección propuesta (NO aplicada al proyecto): MLP con early stopping cuya validación interna respeta duplicados.

MLPClassifier(early_stopping=True) aparta su 10 % interno con train_test_split estratificado y sin grupos, así que
los registros con predictores idénticos quedan a ambos lados y la señal de parada es optimista. Esta clase hace la
misma parada temprana, pero con una partición interna estratificada POR GRUPO de filas idénticas.

Es un equivalente funcional, no una copia bit a bit del criterio de scikit-learn. Usarla en el proyecto exigiría
repetir la búsqueda, la congelación y la evaluación del MLP (ver INFORME_AUDITORIA.md, hallazgo H5).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier


def row_groups(X) -> np.ndarray:
    """Un identificador por fila; filas idénticas comparten identificador."""
    return pd.util.hash_pandas_object(pd.DataFrame(np.asarray(X)), index=False).to_numpy()


class GroupedEarlyStoppingMLP(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden_layer_sizes=(64,), alpha=1e-4, learning_rate_init=1e-3, max_iter=60,
                 n_iter_no_change=5, tol=1e-4, validation_fraction=0.1, random_state=42):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        sgkf = StratifiedGroupKFold(n_splits=round(1 / self.validation_fraction), shuffle=True,
                                    random_state=self.random_state)
        self.inner_train_, self.inner_val_ = next(sgkf.split(X, y, row_groups(X)))
        tr, va = self.inner_train_, self.inner_val_
        net = MLPClassifier(hidden_layer_sizes=self.hidden_layer_sizes, alpha=self.alpha,
                            learning_rate_init=self.learning_rate_init, random_state=self.random_state)
        self.classes_ = np.unique(y)
        best, state, wait, self.validation_scores_ = -np.inf, None, 0, []
        for _ in range(self.max_iter):          # partial_fit = una época sobre el entrenamiento interno
            net.partial_fit(X[tr], y[tr], classes=self.classes_)
            score = net.score(X[va], y[va])
            self.validation_scores_.append(score)
            if score > best + self.tol:
                best, wait = score, 0
                state = ([c.copy() for c in net.coefs_], [b.copy() for b in net.intercepts_])
            else:
                wait += 1
                if wait > self.n_iter_no_change:
                    break
        net.coefs_, net.intercepts_ = state      # pesos de la mejor época
        self.net_, self.n_iter_, self.best_validation_score_ = net, len(self.validation_scores_), best
        return self

    def predict_proba(self, X):
        return self.net_.predict_proba(np.asarray(X, dtype=float))

    def predict(self, X):
        return self.net_.predict(np.asarray(X, dtype=float))
