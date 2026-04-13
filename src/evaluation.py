"""
Module 4 : Évaluation des méthodes d'imputation
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import logging

logger = logging.getLogger(__name__)

TARGET_COLS = ["CRIM", "INDUS", "AGE"]
REGRESSION_FEATURES = ["CRIM", "INDUS", "AGE", "NOX", "RM", "DIS", "TAX", "LSTAT"]
REGRESSION_TARGET = "MEDV"


def compute_descriptive_metrics(df_orig: pd.DataFrame, df_imp: pd.DataFrame) -> dict:
    """
    Compare les statistiques descriptives des variables imputées vs originales.
    Retourne les différences absolues sur la moyenne et l'écart-type.
    """
    cols = TARGET_COLS
    metrics = {}
    for col in cols:
        orig_mean = df_orig[col].mean()
        imp_mean = df_imp[col].mean()
        orig_std = df_orig[col].std()
        imp_std = df_imp[col].std()

        metrics[f"{col}_mean_diff"] = abs(imp_mean - orig_mean)
        metrics[f"{col}_std_diff"] = abs(imp_std - orig_std)

    # Écart moyen global
    metrics["avg_mean_diff"] = np.mean([metrics[f"{c}_mean_diff"] for c in cols])
    metrics["avg_std_diff"] = np.mean([metrics[f"{c}_std_diff"] for c in cols])
    return metrics


def compute_correlation_metrics(df_orig: pd.DataFrame, df_imp: pd.DataFrame) -> dict:
    """
    Compare les matrices de corrélation (sur les colonnes numériques communes).
    Retourne la moyenne des écarts absolus entre matrices.
    """
    num_cols = df_orig.select_dtypes(include=[np.number]).columns.tolist()
    # S'assurer que les deux DataFrames ont les mêmes colonnes
    common_cols = [c for c in num_cols if c in df_imp.columns]

    corr_orig = df_orig[common_cols].corr()
    corr_imp = df_imp[common_cols].corr()

    diff = (corr_orig - corr_imp).abs()
    # Exclure la diagonale (toujours 0)
    mask = ~np.eye(len(common_cols), dtype=bool)
    mean_corr_diff = diff.values[mask].mean()

    return {"mean_corr_diff": mean_corr_diff}


def compute_regression_metrics(
    df_orig: pd.DataFrame, df_imp: pd.DataFrame
) -> dict:
    """
    Entraîne une régression linéaire sur le dataset original et le dataset imputé.
    Compare les coefficients et le R².

    Note : pour complete_case, le nombre de lignes peut différer.
    On utilise les colonnes disponibles dans les deux DataFrames.
    """
    avail_features = [
        f for f in REGRESSION_FEATURES
        if f in df_orig.columns and f in df_imp.columns
        and df_orig[f].notnull().all()
    ]
    if REGRESSION_TARGET not in df_orig.columns:
        return {"r2_orig": np.nan, "r2_imp": np.nan, "coef_diff": np.nan}

    # Dataset original
    X_orig = df_orig[avail_features].dropna()
    y_orig = df_orig.loc[X_orig.index, REGRESSION_TARGET]
    model_orig = LinearRegression()
    model_orig.fit(X_orig, y_orig)
    r2_orig = r2_score(y_orig, model_orig.predict(X_orig))

    # Dataset imputé
    X_imp = df_imp[avail_features].dropna()
    y_imp = df_imp.loc[X_imp.index, REGRESSION_TARGET]
    if len(X_imp) < 10:
        return {"r2_orig": r2_orig, "r2_imp": np.nan, "coef_diff": np.nan}

    model_imp = LinearRegression()
    model_imp.fit(X_imp, y_imp)
    r2_imp = r2_score(y_imp, model_imp.predict(X_imp))

    # Différence moyenne des coefficients (sur les mêmes features)
    coef_diff = np.mean(np.abs(model_orig.coef_ - model_imp.coef_))

    return {
        "r2_orig": r2_orig,
        "r2_imp": r2_imp,
        "r2_diff": abs(r2_orig - r2_imp),
        "coef_diff": coef_diff,
    }


def evaluate_imputation(
    df_orig: pd.DataFrame, df_imp: pd.DataFrame
) -> dict:
    """Évalue une imputation sur les 3 dimensions."""
    metrics = {}
    metrics.update(compute_descriptive_metrics(df_orig, df_imp))
    metrics.update(compute_correlation_metrics(df_orig, df_imp))
    metrics.update(compute_regression_metrics(df_orig, df_imp))
    return metrics


def build_results_table(
    datasets: list[dict],
    df_orig: pd.DataFrame,
    imputation_methods: dict,
) -> pd.DataFrame:
    """
    Construit la table centralisée des résultats.
    Chaque ligne = une expérience (mécanisme × niveau × répétition × méthode).
    """
    from imputation import IMPUTATION_METHODS

    rows = []
    total = len(datasets) * len(IMPUTATION_METHODS)
    done = 0

    for d in datasets:
        df_missing = d["df"]
        for method_name, imp_fn in IMPUTATION_METHODS.items():
            try:
                df_imp = imp_fn(df_missing)
                metrics = evaluate_imputation(df_orig, df_imp)
            except Exception as e:
                logger.warning(
                    f"Erreur {d['mechanism']} lv={d['level']} rep={d['repetition']} "
                    f"méth={method_name}: {e}"
                )
                metrics = {}

            row = {
                "mechanism": d["mechanism"],
                "level": d["level"],
                "repetition": d["repetition"],
                "method": method_name,
                "n_remaining": len(df_imp),
                **metrics,
            }
            rows.append(row)
            done += 1
            if done % 50 == 0:
                logger.info(f"  {done}/{total} expériences traitées...")

    df_results = pd.DataFrame(rows)
    logger.info(f"✓ Table des résultats : {df_results.shape}")
    return df_results


def aggregate_results(df_results: pd.DataFrame) -> pd.DataFrame:
    """
    Agrège les résultats par (mécanisme, niveau, méthode).
    Calcule moyenne et écart-type des métriques.
    """
    metric_cols = [
        c for c in df_results.columns
        if c not in ["mechanism", "level", "repetition", "method", "n_remaining"]
    ]
    agg_dict = {col: ["mean", "std"] for col in metric_cols}

    df_agg = (
        df_results.groupby(["mechanism", "level", "method"])
        .agg(agg_dict)
        .round(4)
    )
    df_agg.columns = ["_".join(c) for c in df_agg.columns]
    df_agg = df_agg.reset_index()
    return df_agg
