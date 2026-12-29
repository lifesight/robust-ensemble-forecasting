"""Choose the 33 series (one third of the panel) for the covariate-free refit.

The subset is fixed before any covariate-free forecast exists, using only information
that does not depend on model performance: each series' mean daily purchases. The 99
series are split into terciles of mean daily purchases, and 11 series are drawn at
random from each tercile with a fixed seed. Run once; the output is committed and the
covariate-free notebook reads the list from it.

Output: data/covfree_subset.csv (series, tercile, mean daily purchases, vertical).
"""
import sys, os as _os
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, pandas as pd
from paths import CORPUS, ROOT

SEED, PER_TERCILE = 20261214, 11

c = pd.read_csv(CORPUS)
s = (c.assign(series=c.SERIES_ID.str[:10])
      .groupby("series").agg(mean_daily_purchases=("ALL_PURCHASES", "mean"),
                             vertical=("ORGANISATION_VERTICAL", "first"),
                             organisation=("ORGANISATION_ID", "first"))
      .sort_index())
s["tercile"] = pd.qcut(s.mean_daily_purchases, 3, labels=["low", "mid", "high"])

rng = np.random.default_rng(SEED)
pick = []
for t in ["low", "mid", "high"]:
    ids = s.index[s.tercile == t].to_numpy()
    pick += list(rng.choice(ids, size=PER_TERCILE, replace=False))

out = s.loc[sorted(pick)].reset_index()[["series", "tercile", "mean_daily_purchases", "vertical", "organisation"]]
out.to_csv(ROOT / "data" / "covfree_subset.csv", index=False)
print(f"{len(out)} series, {out.organisation.nunique()} organisations, seed {SEED}")
print(out.tercile.value_counts().sort_index().to_string())
print(out.vertical.value_counts().to_string())
print("SERIES =", [str(x) for x in out.series])
