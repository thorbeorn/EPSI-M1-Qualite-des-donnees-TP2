"""
Module 3 : Méthodes d'imputation
"""

import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
import logging

logger = logging.getLogger(__name__)

TARGET_COLS = ["CRIM", "INDUS", "AGE"]


def impute_complete_case(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime toutes les lignes contenant au moins une valeur manquante."""
    df_out = df.dropna(subset=TARGET_COLS).copy()
    n_dropped = len(df) - len(df_out)
    if n_dropped > 0:
        logger.debug(f"Complete Case : {n_dropped} lignes supprimées.")
    return df_out


def impute_mean(df: pd.DataFrame) -> pd.DataFrame:
    """Imputation par la moyenne de chaque variable."""
    df_out = df.copy()
    imp = SimpleImputer(strategy="mean")
    df_out[TARGET_COLS] = imp.fit_transform(df_out[TARGET_COLS])
    return df_out


def impute_median(df: pd.DataFrame) -> pd.DataFrame:
    """Imputation par la médiane de chaque variable."""
    df_out = df.copy()
    imp = SimpleImputer(strategy="median")
    df_out[TARGET_COLS] = imp.fit_transform(df_out[TARGET_COLS])
    return df_out


def impute_knn(df: pd.DataFrame, n_neighbors: int = 5) -> pd.DataFrame:
    """Imputation par KNN (k plus proches voisins)."""
    df_out = df.copy()
    # KNN utilise toutes les colonnes numériques pour calculer la distance
    num_cols = df_out.select_dtypes(include=[np.number]).columns.tolist()
    imp = KNNImputer(n_neighbors=n_neighbors)
    df_out[num_cols] = imp.fit_transform(df_out[num_cols])
    return df_out


def impute_mice(df: pd.DataFrame, max_iter: int = 10, random_state: int = 0) -> pd.DataFrame:
    """
    Imputation multiple par équations chaînées (MICE / IterativeImputer).
    Modélise chaque variable avec une régression sur les autres.
    """
    df_out = df.copy()
    num_cols = df_out.select_dtypes(include=[np.number]).columns.tolist()
    imp = IterativeImputer(max_iter=max_iter, random_state=random_state)
    df_out[num_cols] = imp.fit_transform(df_out[num_cols])
    return df_out


# Registre des méthodes disponibles
IMPUTATION_METHODS = {
    "complete_case": impute_complete_case,
    "mean": impute_mean,
    "median": impute_median,
    "knn": impute_knn,
    "mice": impute_mice,
}


def apply_all_imputations(df_missing: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Applique toutes les méthodes d'imputation sur un jeu de données incomplet.
    Retourne un dict {nom_méthode: DataFrame imputé}.
    """
    results = {}
    for name, fn in IMPUTATION_METHODS.items():
        try:
            results[name] = fn(df_missing)
        except Exception as e:
            logger.warning(f"Imputation '{name}' a échoué : {e}")
    return results
