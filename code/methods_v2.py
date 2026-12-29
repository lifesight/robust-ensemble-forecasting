"""Method set, labels and colours for the sixteen-method tables and figures."""
import pandas as pd
from paths import RESULTS

RANKED = ["sarimax", "bayesianpymc", "prophet", "neuralprophet", "catboost",
          "sel_val", "acc_sel", "ens_trimmed", "ens_mean", "ens_wtd", "ens_screened",
          "trimmed5", "mean5", "median5", "fforma", "fforms"]
LABEL = {"ens_trimmed": "Trimmed mean", "ens_wtd": "Ensemble (Weighted)",
         "ens_mean": "Ensemble (Mean)", "ens_screened": "Ensemble (Screened ≥2)",
         "trimmed5": "Trimmed mean, all five", "mean5": "Mean, all five", "median5": "Median, all five",
         "catboost": "CatBoost = full-panel sel.", "sel_val": "Per-series val-selected",
         "acc_sel": "Accumulating sel.", "fforma": "FFORMA", "fforms": "FFORMS",
         "bayesianpymc": "BayesianPyMC", "neuralprophet": "NeuralProphet", "prophet": "Prophet",
         "sarimax": "SARIMAX"}
PALETTE = {"sarimax": "#4C72B0", "bayesianpymc": "#DD8452", "prophet": "#8C8C8C",
           "neuralprophet": "#C44E52", "catboost": "#8172B3", "sel_val": "#B07AA1", "acc_sel": "#D4A6C8",
           "ens_mean": "#4FA37A", "ens_wtd": "#2E8B57", "ens_trimmed": "#1a7a4f", "ens_screened": "#7CC6A0",
           "trimmed5": "#3B9C6E", "mean5": "#8FD1A8", "median5": "#5BB387",
           "fforma": "#E1A33A", "fforms": "#B8860B"}
COMBOS = {"ens_trimmed", "ens_wtd", "ens_mean", "ens_screened", "trimmed5", "mean5", "median5"}
LEARNED = {"fforma", "fforms"}
SELECTION = {"sel_val", "acc_sel"}


def load_v2():
    """Per-cell RelMAE of the 16 ranked methods (written by code/supp_extended_comparison.py)."""
    L = pd.read_csv(RESULTS / "percell_test_metrics_v2.csv", index_col=[0, 1])
    return L[RANKED]
