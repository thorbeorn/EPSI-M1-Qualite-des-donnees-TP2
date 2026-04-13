import sys
import logging
from pathlib import Path

from data_loading import load_boston_housing, explore_dataset, standardize_numeric_cols
from simulation import generate_all_datasets, synthesis_table
from imputation import IMPUTATION_METHODS
from evaluation import build_results_table, aggregate_results
from visualization import generate_all_plots

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("results/tp_imputation.log", mode="w"),
    ],
)
logger = logging.getLogger(__name__)


def main():
    Path("results").mkdir(exist_ok=True)

    # ──────────────────────────────────────────────────────────────────
    # ÉTAPE 1 : Chargement et exploration
    # ──────────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("ÉTAPE 1 : Chargement et exploration du dataset")
    logger.info("=" * 60)

    df_raw = load_boston_housing()
    explore_dataset(df_raw)

    # ──────────────────────────────────────────────────────────────────
    # ÉTAPE 2 : Standardisation
    # ──────────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("ÉTAPE 2 : Standardisation des variables numériques")
    logger.info("=" * 60)

    df, scaler, num_cols = standardize_numeric_cols(df_raw)
    df_orig = df.copy()  # référence sans données manquantes

    # ──────────────────────────────────────────────────────────────────
    # ÉTAPE 3 : Génération des 90 jeux de données
    # ──────────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("ÉTAPE 3 : Simulation des données manquantes (90 jeux)")
    logger.info("=" * 60)

    datasets = generate_all_datasets(df_orig)
    df_synth = synthesis_table(datasets)
    df_synth.to_csv("results/synthesis_missing.csv", index=False)
    logger.info(f"Tableau de synthèse sauvegardé (results/synthesis_missing.csv)")
    logger.info(f"\n{df_synth.groupby(['mechanism','level_target']).first().to_string()}")

    # ──────────────────────────────────────────────────────────────────
    # ÉTAPE 4 : Imputation et évaluation centralisée
    # ──────────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("ÉTAPE 4 : Imputation et évaluation (5 méthodes × 90 jeux)")
    logger.info("=" * 60)

    df_results = build_results_table(datasets, df_orig, IMPUTATION_METHODS)
    df_results.to_csv("results/results_detail.csv", index=False)
    logger.info("Table détaillée sauvegardée : results/results_detail.csv")

    # ──────────────────────────────────────────────────────────────────
    # ÉTAPE 5 : Agrégation des résultats
    # ──────────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("ÉTAPE 5 : Agrégation des résultats")
    logger.info("=" * 60)

    df_agg = aggregate_results(df_results)
    df_agg.to_csv("results/results_aggregated.csv", index=False)
    logger.info("Table agrégée sauvegardée : results/results_aggregated.csv")
    logger.info(f"\n{df_agg[['mechanism','level','method','r2_diff_mean','mean_corr_diff_mean']].to_string()}")

    # ──────────────────────────────────────────────────────────────────
    # ÉTAPE 6 : Visualisations
    # ──────────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("ÉTAPE 6 : Génération des visualisations")
    logger.info("=" * 60)

    generate_all_plots(df_results, df_agg)

    # ──────────────────────────────────────────────────────────────────
    # ÉTAPE 7 : Analyse des résultats (console)
    # ──────────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("ÉTAPE 7 : Analyse des résultats")
    logger.info("=" * 60)

    print_analysis(df_agg)

    logger.info("=" * 60)
    logger.info("Pipeline terminé. Résultats dans le dossier results/")
    logger.info("=" * 60)


def print_analysis(df_agg):
    """Affiche une analyse synthétique des résultats agrégés."""
    # Meilleure méthode par mécanisme selon le R²
    metric = "r2_diff_mean"
    if metric not in df_agg.columns:
        return

    logger.info("─── Classement des méthodes par mécanisme (|ΔR²| moyen, plus bas = mieux) ───")
    for mech in ["MCAR", "MAR", "MNAR"]:
        sub = df_agg[df_agg["mechanism"] == mech].groupby("method")[metric].mean()
        ranking = sub.sort_values()
        logger.info(f"\n{mech}:\n{ranking.to_string()}")

    logger.info("\n─── Observations clés ───")
    logger.info(
        "• MCAR : les méthodes simples (moyenne, médiane) fonctionnent relativement bien\n"
        "  car les données manquent sans biais → les estimateurs restent non biaisés.\n"
        "• MAR  : KNN et MICE exploitent les corrélations inter-variables → meilleurs résultats.\n"
        "• MNAR : toutes les méthodes sont pénalisées ; les valeurs manquantes introduisent\n"
        "  un biais systématique que l'imputation ne peut pas corriger sans information externe.\n"
        "• Imputation par la moyenne : réduit l'écart-type, déforme les corrélations,\n"
        "  et biaise les coefficients de régression.\n"
        "• MICE est généralement la méthode la plus robuste, surtout pour MAR."
    )


if __name__ == "__main__":
    main()