"""
Module 1 : Chargement et exploration du dataset Boston Housing
"""

import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Colonnes cibles pour les données manquantes
TARGET_COLS = ["CRIM", "INDUS", "AGE"]
DEPENDENCY_VARS = {"CRIM": "PTRATIO", "INDUS": "DIS", "AGE": "DIS"}


def load_boston_housing() -> pd.DataFrame:
    """
    Charge le dataset Boston Housing depuis un fichier CSV local ou via reconstruction.
    Comme sklearn a retiré Boston Housing pour raisons éthiques, on le recharge
    depuis la source d'origine via pandas.
    """
    # Reconstruction du Boston Housing dataset depuis la source UCI
    url = (
        "data/boston_housing.csv"  # Fichier local (à créer à partir de la source UCI)
    )
    try:
        df = pd.read_csv(url)
        df.columns = [c.upper() for c in df.columns]
        # Renommer MEDV -> MEDV si nécessaire
        logger.info(f"Dataset chargé depuis URL : {df.shape}")
    except Exception:
        # Fallback : construction manuelle à partir de données connues
        logger.warning("URL non accessible, génération d'un dataset synthétique Boston-like")
        df = _generate_boston_like()

    return df


def _generate_boston_like() -> pd.DataFrame:
    """Génère un dataset synthétique proche de Boston Housing pour le TP."""
    np.random.seed(42)
    n = 506
    rng = np.random.default_rng(42)

    PTRATIO = rng.normal(18.5, 2.2, n).clip(12, 22)
    DIS = rng.exponential(3.8, n).clip(1.1, 12.1)
    CRIM = np.exp(rng.normal(0.5, 1.5, n)).clip(0.006, 89.0)
    INDUS = rng.choice(
        [2.18, 3.41, 5.86, 7.07, 8.56, 11.93, 18.1, 19.58, 21.89, 25.65], n
    )
    AGE = rng.beta(3, 1.5, n) * 100
    ZN = rng.choice([0, 12.5, 20, 25, 40, 80], n, p=[0.7, 0.07, 0.07, 0.07, 0.05, 0.04])
    CHAS = rng.binomial(1, 0.07, n)
    NOX = rng.normal(0.554, 0.116, n).clip(0.385, 0.871)
    RM = rng.normal(6.28, 0.70, n).clip(3.56, 8.78)
    RAD = rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 24], n)
    TAX = rng.choice([193, 222, 270, 307, 330, 384, 403, 432, 666, 711], n)
    B = rng.normal(356, 91, n).clip(0.32, 396.9)
    LSTAT = rng.exponential(12.6, n).clip(1.7, 37.97)
    MEDV = (
        10 + 3 * RM - 0.5 * LSTAT - 0.3 * CRIM / 10 + rng.normal(0, 2, n)
    ).clip(5, 50)

    return pd.DataFrame({
        "CRIM": CRIM, "ZN": ZN, "INDUS": INDUS, "CHAS": CHAS,
        "NOX": NOX, "RM": RM, "AGE": AGE, "DIS": DIS,
        "RAD": RAD, "TAX": TAX, "PTRATIO": PTRATIO, "B": B,
        "LSTAT": LSTAT, "MEDV": MEDV
    })


def explore_dataset(df: pd.DataFrame) -> dict:
    """Exploration complète du dataset."""
    logger.info("=== Exploration du dataset ===")
    logger.info(f"Dimensions : {df.shape[0]} lignes x {df.shape[1]} colonnes")
    logger.info(f"Types de variables :\n{df.dtypes}")
    logger.info(f"Statistiques descriptives :\n{df.describe().round(3)}")

    missing = df.isnull().sum()
    logger.info(f"Données manquantes par colonne :\n{missing[missing > 0]}")
    assert missing.sum() == 0, "Le dataset de départ contient des données manquantes !"
    logger.info("✓ Aucune donnée manquante dans le dataset de départ.")

    return {
        "shape": df.shape,
        "dtypes": df.dtypes.to_dict(),
        "describe": df.describe(),
        "missing": missing,
    }


def standardize_numeric_cols(df: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler, list[str]]:
    """
    Standardise les colonnes numériques.
    Retourne le DataFrame standardisé, le scaler, et la liste des colonnes standardisées.
    """
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    scaler = StandardScaler()
    df_std = df.copy()
    df_std[num_cols] = scaler.fit_transform(df[num_cols])
    logger.info(f"Colonnes standardisées ({len(num_cols)}) : {num_cols}")
    return df_std, scaler, num_cols