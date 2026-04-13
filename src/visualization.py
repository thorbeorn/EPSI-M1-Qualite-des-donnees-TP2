"""
Module 5 : Visualisation des résultats
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Palette cohérente par méthode
METHOD_COLORS = {
    "complete_case": "#E63946",
    "mean":          "#F4A261",
    "median":        "#2A9D8F",
    "knn":           "#457B9D",
    "mice":          "#6A0572",
}
METHOD_LABELS = {
    "complete_case": "Cas complets",
    "mean":          "Moyenne",
    "median":        "Médiane",
    "knn":           "KNN",
    "mice":          "MICE",
}


def plot_boxplot_r2(df_results: pd.DataFrame, save: bool = True):
    """
    Boxplot du R² par méthode d'imputation, facetté par mécanisme.
    """
    if "r2_diff" not in df_results.columns:
        logger.warning("Colonne 'r2_diff' absente.")
        return

    mechanisms = df_results["mechanism"].unique()
    fig, axes = plt.subplots(1, len(mechanisms), figsize=(14, 5), sharey=True)
    fig.suptitle("Écart de R² (|R²_orig − R²_imp|) par méthode et mécanisme",
                 fontsize=14, fontweight="bold", y=1.02)

    for ax, mech in zip(axes, mechanisms):
        subset = df_results[df_results["mechanism"] == mech]
        order = list(METHOD_LABELS.keys())
        order = [m for m in order if m in subset["method"].values]
        palette = {m: METHOD_COLORS[m] for m in order}
        sns.boxplot(
            data=subset, x="method", y="r2_diff",
            order=order, palette=palette, ax=ax,
            linewidth=1.2, flierprops=dict(marker=".", markersize=4)
        )
        ax.set_title(mech, fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("|ΔR²|" if ax == axes[0] else "")
        ax.set_xticklabels(
            [METHOD_LABELS.get(t.get_text(), t.get_text()) for t in ax.get_xticklabels()],
            rotation=25, ha="right", fontsize=9
        )
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    if save:
        path = RESULTS_DIR / "boxplot_r2_diff.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"✓ Sauvegardé : {path}")
    plt.close()


def plot_heatmap_performance(df_agg: pd.DataFrame, metric: str = "r2_diff_mean",
                              save: bool = True):
    """
    Heatmap : performance des méthodes selon le niveau et le mécanisme.
    Une heatmap par mécanisme, lignes = méthodes, colonnes = niveaux.
    """
    if metric not in df_agg.columns:
        logger.warning(f"Colonne '{metric}' absente de df_agg.")
        return

    mechanisms = df_agg["mechanism"].unique()
    fig, axes = plt.subplots(1, len(mechanisms), figsize=(14, 4))
    fig.suptitle(f"Heatmap — {metric}", fontsize=13, fontweight="bold")

    for ax, mech in zip(axes, mechanisms):
        pivot = df_agg[df_agg["mechanism"] == mech].pivot(
            index="method", columns="level", values=metric
        )
        # Réordonner les lignes
        order = [m for m in METHOD_LABELS.keys() if m in pivot.index]
        pivot = pivot.loc[order]
        pivot.index = [METHOD_LABELS.get(m, m) for m in pivot.index]

        sns.heatmap(
            pivot, ax=ax, annot=True, fmt=".3f",
            cmap="YlOrRd", linewidths=0.5, linecolor="white",
            cbar=ax == axes[-1],
        )
        ax.set_title(mech, fontsize=11, fontweight="bold")
        ax.set_xlabel("Niveau de données manquantes")
        ax.set_ylabel("" if ax != axes[0] else "Méthode")

    plt.tight_layout()
    if save:
        fname = f"heatmap_{metric}.png"
        path = RESULTS_DIR / fname
        plt.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"✓ Sauvegardé : {path}")
    plt.close()


def plot_mean_diff_by_variable(df_results: pd.DataFrame, save: bool = True):
    """
    Boxplot des écarts de moyenne par variable et par méthode.
    """
    from simulation import TARGET_COLS

    cols_to_plot = [f"{c}_mean_diff" for c in TARGET_COLS if f"{c}_mean_diff" in df_results.columns]
    if not cols_to_plot:
        return

    fig, axes = plt.subplots(1, len(cols_to_plot), figsize=(14, 5), sharey=False)
    fig.suptitle("Écart de moyenne (|μ_imp − μ_orig|) par variable et méthode",
                 fontsize=13, fontweight="bold")

    for ax, col in zip(axes, cols_to_plot):
        var_name = col.replace("_mean_diff", "")
        order = [m for m in METHOD_LABELS.keys() if m in df_results["method"].values]
        palette = {m: METHOD_COLORS[m] for m in order}
        sns.boxplot(
            data=df_results, x="method", y=col,
            order=order, palette=palette, ax=ax,
            linewidth=1.2
        )
        ax.set_title(var_name, fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("|Δμ|" if ax == axes[0] else "")
        ax.set_xticklabels(
            [METHOD_LABELS.get(t.get_text(), t.get_text()) for t in ax.get_xticklabels()],
            rotation=25, ha="right", fontsize=9
        )
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    if save:
        path = RESULTS_DIR / "boxplot_mean_diff.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"✓ Sauvegardé : {path}")
    plt.close()


def plot_corr_diff_heatmap(df_agg: pd.DataFrame, save: bool = True):
    """Heatmap de la différence de corrélation moyenne."""
    plot_heatmap_performance(df_agg, metric="mean_corr_diff_mean", save=save)


def generate_all_plots(df_results: pd.DataFrame, df_agg: pd.DataFrame):
    """Génère tous les graphiques."""
    logger.info("Génération des visualisations...")
    plot_boxplot_r2(df_results)
    plot_heatmap_performance(df_agg, metric="r2_diff_mean")
    plot_heatmap_performance(df_agg, metric="mean_corr_diff_mean")
    plot_mean_diff_by_variable(df_results)
    logger.info("✓ Toutes les visualisations ont été générées dans results/")
