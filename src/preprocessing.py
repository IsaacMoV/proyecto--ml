"""Preprocesadores por tipo de modelo. Todo se ajusta dentro del Pipeline (por fold), sin fugas."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from .data import CATEGORICAL


# Selectores por nombre (funciones de módulo: serializables y tolerantes a subconjuntos de columnas).
def cat_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c in CATEGORICAL]


def num_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in CATEGORICAL]


def log1p_nonneg(x):
    """log(1+x) para conteos, bytes, tasas y tiempos (todos >= 0 y con colas muy largas)."""
    return np.log1p(np.clip(x, 0, None))


class CategoryCaster(BaseEstimator, TransformerMixin):
    """Convierte categóricas a dtype `category` con niveles aprendidos en el ajuste.

    Para HistGradientBoosting (categorical_features='from_dtype'): evita one-hot y no densifica.
    Una categoría no vista se convierte en faltante, que el modelo maneja de forma nativa.
    """

    def fit(self, X, y=None):
        self.categories_ = {c: sorted(X[c].dropna().astype(str).unique()) for c in cat_cols(X)}
        return self

    def transform(self, X):
        X = X.copy()
        for col, cats in self.categories_.items():
            values = X[col].astype(str)
            X[col] = pd.Categorical(values.where(values.isin(cats)), categories=cats)
        return X


class TopKColumns(BaseEstimator, TransformerMixin):
    """Selección de variables originales aprendida en el ajuste (para la ablación).

    Ordena las columnas por importancia de un ExtraTrees sobre codificación ordinal
    y conserva las k mejores. Va antes del preprocesador, así se reaprende en cada fold.
    """

    def __init__(self, k=20, random_state=42):
        self.k = k
        self.random_state = random_state

    def fit(self, X, y):
        enc = ColumnTransformer(
            [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols)],
            remainder="passthrough", verbose_feature_names_out=False).set_output(transform="pandas")
        Z = enc.fit_transform(X)
        forest = ExtraTreesClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=1,
                                      random_state=self.random_state).fit(Z, y)
        order = np.argsort(-forest.feature_importances_)[: self.k]
        keep = set(Z.columns[order])
        self.columns_ = [c for c in X.columns if c in keep]
        return self

    def transform(self, X):
        return X[self.columns_]


def make_preprocessor(kind: str, min_frequency: int = 20):
    """kind: 'scaled' (lineales, k-NN, SVM, MLP, NB), 'onehot' (árboles) o 'native' (HGB)."""
    if kind == "native":
        return CategoryCaster()
    num_steps = [("imputar", SimpleImputer(strategy="median"))]
    if kind == "scaled":
        num_steps += [("log1p", FunctionTransformer(log1p_nonneg, feature_names_out="one-to-one")),
                      ("escalar", StandardScaler())]
    elif kind != "onehot":
        raise ValueError(f"Preprocesador desconocido: {kind}")
    cat = Pipeline([
        ("imputar", SimpleImputer(strategy="constant", fill_value="desconocido")),
        # Salida densa: ~39 numéricas + <60 indicadoras; 140k filas x 100 col x 8 B ≈ 112 MB, cabe en 8 GB.
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency,
                                 sparse_output=False)),
    ])
    return ColumnTransformer([("num", Pipeline(num_steps), num_cols), ("cat", cat, cat_cols)],
                             verbose_feature_names_out=False)
