# TP — Données manquantes et méthodes d'imputation

## Contexte

Ce projet Python implémente un pipeline complet d'analyse des données manquantes sur le dataset **Boston Housing**, en simulant différents mécanismes (MCAR, MAR, MNAR) et en comparant 5 méthodes d'imputation.

---

## Structure du projet

```
tp_imputation/
├── requirements.txt
├── README.md
├── src/
│   ├── main.py 
│   ├── data_loading.py       # Chargement, exploration, standardisation
│   ├── simulation.py         # Génération des 90 jeux de données manquantes
│   ├── imputation.py         # 5 méthodes d'imputation
│   ├── evaluation.py         # Métriques et table des résultats
│   └── visualization.py      # Graphiques (boxplots, heatmaps)
├── data/                     # (optionnel) données brutes
└── results/                  # Fichiers générés (CSV, PNG, log)
```

---

## Installation

```bash
# 1. Créer un environnement virtuel
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate.bat     # Windows

# 2. Installer les dépendances
pip install -r requirements.txt
```

---

## Exécution

```bash
python src/main.py
```

Les résultats sont générés dans `results/` :

| Fichier | Description |
|---|---|
| `synthesis_missing.csv` | Tableau de synthèse des données manquantes simulées |
| `results_detail.csv` | Table détaillée (1 ligne par expérience) |
| `results_aggregated.csv` | Table agrégée (moyenne + écart-type par combinaison) |
| `boxplot_r2_diff.png` | Boxplot de l'écart de R² par méthode et mécanisme |
| `heatmap_r2_diff_mean.png` | Heatmap des performances |
| `heatmap_mean_corr_diff_mean.png` | Heatmap des écarts de corrélation |
| `boxplot_mean_diff.png` | Écarts de moyennes par variable |
| `tp_imputation.log` | Journal d'exécution |

---

## Mécanismes simulés

| Mécanisme | Description | Variables |
|---|---|---|
| **MCAR** | Manquant complètement aléatoire | CRIM, INDUS, AGE |
| **MAR** | Manquant dépendant d'une autre variable observée | CRIM←PTRATIO, INDUS/AGE←DIS |
| **MNAR** | Manquant dépendant de la variable elle-même | CRIM, INDUS, AGE (valeurs élevées) |

## Méthodes d'imputation

| Méthode | Description |
|---|---|
| `complete_case` | Suppression des lignes incomplètes |
| `mean` | Imputation par la moyenne |
| `median` | Imputation par la médiane |
| `knn` | K plus proches voisins (k=5) |
| `mice` | Imputation multiple par équations chaînées |

---

## Paramètres de simulation

- **3 mécanismes** × **3 niveaux** (25, 50, 100 valeurs manquantes) × **10 répétitions** = **90 jeux de données**
- Reproductibilité garantie par `random_state` basé sur le triplet (mécanisme, niveau, répétition)

---

## Réflexions

**Pourquoi partir d'un dataset sans données manquantes ?**
Cela permet d'avoir une référence de vérité terrain pour évaluer objectivement chaque méthode d'imputation. Sans cette référence, on ne peut pas mesurer l'écart introduit par chaque méthode.

**Pourquoi ne pas conclure sur un seul jeu de données ?**
Un seul jeu est soumis à la variabilité aléatoire de l'échantillonnage. Seuls les résultats agrégés sur 10 répétitions permettent de distinguer une tendance réelle du bruit.

**Pourquoi la moyenne est-elle problématique ?**
Elle réduit artificiellement la variance, déforme les distributions, et biaise les matrices de corrélation — surtout avec des taux élevés de données manquantes.

**Quelle méthode recommander en pratique ?**
MICE (imputation multiple) est le choix le plus robuste, car elle modélise les relations entre variables et produit plusieurs imputations plausibles, permettant d'estimer l'incertitude liée aux données manquantes.