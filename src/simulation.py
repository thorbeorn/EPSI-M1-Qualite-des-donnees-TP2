"""
Module 2 : Simulation des données manquantes (MCAR, MAR, MNAR)
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

TARGET_COLS = ["CRIM", "INDUS", "AGE"]
DEPENDENCY_VARS = {"CRIM": "PTRATIO", "INDUS": "DIS", "AGE": "DIS"}


def _inject_missing(df: pd.DataFrame, col: str, indices: np.ndarray) -> pd.DataFrame:
    """Injecte des NaN à des indices donnés pour une colonne."""
    df_out = df.copy()
    df_out.loc[indices, col] = np.nan
    return df_out


# ─────────────────────────────────────────────
# MCAR : Missing Completely At Random
# ─────────────────────────────────────────────

def simulate_mcar(df: pd.DataFrame, n_missing: int, random_state: int = 42) -> pd.DataFrame:
    """
    Supprime aléatoirement n_missing valeurs pour chacune des variables cibles,
    indépendamment entre variables.
    """
    rng = np.random.default_rng(random_state)
    df_out = df.copy()
    n = len(df)
    for col in TARGET_COLS:
        idx = rng.choice(n, size=min(n_missing, n), replace=False)
        df_out.loc[idx, col] = np.nan
    return df_out


# ─────────────────────────────────────────────
# MAR : Missing At Random
# ─────────────────────────────────────────────

def simulate_mar(df: pd.DataFrame, n_missing: int, random_state: int = 42) -> pd.DataFrame:
    """
    La probabilité d'être manquant dépend d'une autre variable observée :
    - CRIM  dépend de PTRATIO (plus PTRATIO est élevé, plus CRIM risque d'être manquant)
    - INDUS dépend de DIS     (plus DIS est élevé, plus INDUS risque d'être manquant)
    - AGE   dépend de DIS     (idem)

    Règle : on calcule une probabilité proportionnelle au rang de la variable
    de dépendance, puis on tire sans remise selon ces poids.
    """
    rng = np.random.default_rng(random_state)
    df_out = df.copy()
    n = len(df)

    for col in TARGET_COLS:
        dep_var = DEPENDENCY_VARS[col]
        # Poids proportionnels au rang (les valeurs les plus élevées de dep_var
        # ont une probabilité plus forte d'être manquantes)
        ranks = df[dep_var].rank(method="first").values
        probs = ranks / ranks.sum()
        idx = rng.choice(n, size=min(n_missing, n), replace=False, p=probs)
        df_out.loc[idx, col] = np.nan

    return df_out


# ─────────────────────────────────────────────
# MNAR : Missing Not At Random
# ─────────────────────────────────────────────

def simulate_mnar(df: pd.DataFrame, n_missing: int, random_state: int = 42) -> pd.DataFrame:
    """
    La probabilité d'être manquant dépend de la variable elle-même :
    - CRIM, INDUS, AGE : les valeurs les plus élevées sont plus souvent manquantes.

    Règle : probabilité proportionnelle au rang de la variable elle-même
    (valeurs extrêmes / élevées → plus susceptibles d'être manquantes).
    """
    rng = np.random.default_rng(random_state)
    df_out = df.copy()
    n = len(df)

    for col in TARGET_COLS:
        ranks = df[col].rank(method="first").values
        probs = ranks / ranks.sum()
        idx = rng.choice(n, size=min(n_missing, n), replace=False, p=probs)
        df_out.loc[idx, col] = np.nan

    return df_out


# ─────────────────────────────────────────────
# Génération des 90 jeux de données
# ─────────────────────────────────────────────

MECHANISMS = {
    "MCAR": simulate_mcar,
    "MAR": simulate_mar,
    "MNAR": simulate_mnar,
}
LEVELS = [25, 50, 100]
N_REPETITIONS = 10


def generate_all_datasets(df: pd.DataFrame) -> list[dict]:
    """
    Génère les 90 jeux de données : 3 mécanismes × 3 niveaux × 10 répétitions.
    Retourne une liste de dictionnaires avec les métadonnées et le DataFrame.
    """
    datasets = []
    total = 0

    for mechanism, sim_fn in MECHANISMS.items():
        for level in LEVELS:
            for rep in range(1, N_REPETITIONS + 1):
                seed = hash((mechanism, level, rep)) % (2**31)
                df_missing = sim_fn(df, n_missing=level, random_state=seed)

                # Comptage réel des valeurs manquantes
                real_missing = {
                    col: int(df_missing[col].isnull().sum()) for col in TARGET_COLS
                }

                datasets.append({
                    "mechanism": mechanism,
                    "level": level,
                    "repetition": rep,
                    "random_state": seed,
                    "df": df_missing,
                    "real_missing": real_missing,
                })
                total += 1

    logger.info(f"✓ {total} jeux de données générés.")
    return datasets


def synthesis_table(datasets: list[dict]) -> pd.DataFrame:
    """Produit le tableau de synthèse des données manquantes."""
    rows = []
    for d in datasets:
        row = {
            "mechanism": d["mechanism"],
            "level_target": d["level"],
            "repetition": d["repetition"],
        }
        for col in TARGET_COLS:
            row[f"missing_{col}"] = d["real_missing"][col]
        rows.append(row)
    return pd.DataFrame(rows)
