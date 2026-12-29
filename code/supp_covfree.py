"""Covariate-free check: compare the base models refitted without media spend
(code/fitting/covariate_free_refit.ipynb) with the deposited forecasts, which use realized
spend, on the same cells of the 33-series subset (data/covfree_subset.csv).

Input: the notebook's output unzipped into results/covfree/ (one folder per series with
rows.json and per_period/<series>__o<k>.csv), or another folder given with --covfree.

Pre-specified comparisons, each computed for both runs on the cells complete in both:
  1. mean RelMAE of each base model, and how often each is best in a cell;
  2. trimmed mean minus per-series selection (cells, series, series-bootstrap interval);
  3. hit rate of per-series selection against 20%, and the validation-test rank correlation;
  4. trimmed mean of all five models minus the best single model of that run.

Outputs: results/covfree_percell.csv, results/covfree_summary.csv and a console report.
Usage: python code/supp_covfree.py [--covfree results/covfree]
"""
import sys, os as _os, json, argparse
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
from paths import ROOT, FORECASTS, RESULTS, VALIDATION_SUMMARY

BASE = ["sarimax", "bayesianpymc", "prophet", "neuralprophet", "catboost"]
METHODS = BASE + ["sel_val", "ens_trimmed", "trimmed5", "mean5", "median5"]

ap = argparse.ArgumentParser(); ap.add_argument("--covfree", default=str(RESULTS / "covfree")); a = ap.parse_args()
SUB = pd.read_csv(ROOT / "data" / "covfree_subset.csv").series.tolist()
if not _os.path.isdir(a.covfree):
    print(f"supp_covfree.py: {a.covfree} not found; run code/fitting/covariate_free_refit.ipynb "
          "and unzip its output there first. Nothing to do.")
    sys.exit(0)
vs = pd.read_csv(VALIDATION_SUMMARY)


def load_with_spend(s, k):
    f = FORECASTS / f"{s}_origin{k}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    v = vs[(vs.series == s) & (vs.origin == k)].set_index("model").val_mape
    return d, {m: float(v[m]) for m in BASE if m in v.index and np.isfinite(v[m])}


def load_covfree(s, k):
    f = _os.path.join(a.covfree, s, "per_period", f"{s}__o{k}.csv")
    rj = _os.path.join(a.covfree, s, "rows.json")
    if not (_os.path.exists(f) and _os.path.exists(rj)):
        return None
    rows = json.load(open(rj))
    val = {r["model"]: float(r["val_mape"]) for r in rows
           if r.get("origin") == k and r.get("model") in BASE and not r.get("error")
           and r.get("val_mape") is not None and np.isfinite(float(r["val_mape"]))}
    return pd.read_csv(f), val


def score(d, val):
    """Per-cell RelMAE of every method, exactly as in the paper (negative forecasts set to zero)."""
    y, nv = d.actual.to_numpy(float), d.naive.to_numpy(float)
    P = {m: np.clip(d[f"{m}__yhat"].to_numpy(float), 0.0, None) for m in BASE}
    nmae = np.mean(np.abs(y - nv)); rel = lambda f: float(np.mean(np.abs(y - f)) / nmae)
    out = {m: rel(P[m]) for m in BASE}
    pick = min(BASE, key=lambda m: val[m]); out["sel_val"] = out[pick]
    fam = "prophet" if val["prophet"] <= val["neuralprophet"] else "neuralprophet"
    M4 = np.sort(np.vstack([P[m] for m in (fam, "catboost", "sarimax", "bayesianpymc")]), 0)
    M5 = np.vstack([P[m] for m in BASE])
    out["ens_trimmed"] = rel(M4[1:-1].mean(0))
    out["trimmed5"] = rel(np.sort(M5, 0)[1:-1].mean(0))
    out["mean5"] = rel(M5.mean(0)); out["median5"] = rel(np.median(M5, 0))
    test_mape = [float(np.mean(np.abs(y - P[m]) / y)) for m in BASE]
    out["_pick"] = pick; out["_best"] = min(BASE, key=lambda m: out[m])
    out["_rho"] = float(stats.spearmanr([val[m] for m in BASE], test_mape).statistic)
    return out


rows, skipped = [], []
for s in SUB:
    for k in range(3):
        w, c = load_with_spend(s, k), load_covfree(s, k)
        ok = (w is not None and c is not None
              and all(f"{m}__yhat" in w[0] for m in BASE) and all(f"{m}__yhat" in c[0] for m in BASE)
              and len(w[1]) == 5 and len(c[1]) == 5)
        if not ok:
            skipped.append((s, k)); continue
        if not np.array_equal(w[0].actual.to_numpy(), c[0].actual.to_numpy()):
            raise SystemExit(f"test windows differ for {s} origin {k}: the runs are not comparable")
        for arm, (d, val) in (("with_spend", w), ("no_spend", c)):
            rows.append(dict(series=s, origin=k, arm=arm, **score(d, val)))
R = pd.DataFrame(rows)
if R.empty:
    raise SystemExit(f"no cell is complete in both runs; is the covariate-free output in {a.covfree}?")
R.to_csv(RESULTS / "covfree_percell.csv", index=False)

# The with-spend arm must reproduce the paper's per-cell values exactly.
V2 = pd.read_csv(RESULTS / "percell_test_metrics_v2.csv", index_col=[0, 1])
W = R[R.arm == "with_spend"].set_index(["series", "origin"])
dev = max(float((W[m] - V2.loc[W.index, m]).abs().max()) for m in METHODS)
assert dev < 1e-9, f"with-spend values do not match the paper (max deviation {dev:.2e})"

cells = R[R.arm == "no_spend"][["series", "origin"]].apply(tuple, axis=1).tolist()
not_run = sorted({s for s, _ in skipped if not _os.path.isdir(_os.path.join(a.covfree, s))})
partial = [(s, k) for s, k in skipped if s not in not_run]
print(f"Cells complete in both runs: {len(cells)} of {3 * len(SUB)} ({R.series.nunique()} series). "
      f"Series not run yet: {len(not_run)}. Incomplete cells in series that were run: {partial if partial else 'none'}")
print(f"With-spend arm reproduces the paper's per-cell values (max deviation {dev:.1e}).\n")


def sboot(df, col, B=4000, seed=0):
    """Series-clustered bootstrap 95% interval for the mean of a per-cell column."""
    g = df.groupby("series")[col].agg(["sum", "count"]); rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(B, len(g)))
    m = g["sum"].to_numpy()[idx].sum(1) / g["count"].to_numpy()[idx].sum(1)
    return np.percentile(m, [2.5, 97.5])


summ = []
for arm in ["with_spend", "no_spend"]:
    X = R[R.arm == arm].copy(); n = len(X)
    lab = "WITH realized spend (as in the paper)" if arm == "with_spend" else "WITHOUT spend (covariate-free refit)"
    print(f"=== {lab}, {n} cells ===")
    # 1. base models
    T = pd.DataFrame({"mean_relmae": X[BASE].mean(), "share_best": X._best.value_counts(normalize=True).reindex(BASE).fillna(0)})
    print("1. Base models:\n" + T.sort_values("mean_relmae").round(3).to_string())
    for m in BASE:
        summ.append(dict(arm=arm, item="base_mean_relmae", method=m, value=X[m].mean()))
    # 2. trimmed mean vs per-series selection
    X["d"] = X.ens_trimmed - X.sel_val; sd = X.groupby("series").d.mean(); lo, hi = sboot(X, "d")
    pc, ps = stats.wilcoxon(X.d).pvalue, stats.wilcoxon(sd).pvalue
    print(f"2. Trimmed {X.ens_trimmed.mean():.3f} vs per-series selection {X.sel_val.mean():.3f}: "
          f"difference {X.d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], trimmed better in {(X.d < 0).sum()}/{n} cells "
          f"(p={pc:.1e}) and {(sd < 0).sum()}/{len(sd)} series (p={ps:.1e})")
    summ += [dict(arm=arm, item="trimmed_minus_perseries", method="ens_trimmed", value=X.d.mean(), lo=lo, hi=hi,
                  cells_better=int((X.d < 0).sum()), n_cells=n, p_cells=pc,
                  series_better=int((sd < 0).sum()), n_series=len(sd), p_series=ps)]
    # 3. ranking diagnostics
    hit = int((X._pick == X._best).sum()); bp = stats.binomtest(hit, n, 0.2).pvalue; rlo, rhi = sboot(X, "_rho")
    print(f"3. Per-series selection picks the test-best model in {hit}/{n} = {hit / n:.1%} of cells "
          f"(binomial p={bp:.2f} against 20%); validation-test rank correlation {X._rho.mean():.2f} [{rlo:.2f}, {rhi:.2f}]")
    summ += [dict(arm=arm, item="hit_rate", value=hit / n, p_cells=bp, n_cells=n),
             dict(arm=arm, item="rank_correlation", value=X._rho.mean(), lo=rlo, hi=rhi, n_cells=n)]
    # 4. no-validation combination vs the best single model of this run
    best = X[BASE].mean().idxmin(); X["e"] = X.trimmed5 - X[best]; elo, ehi = sboot(X, "e")
    print(f"4. Trimmed mean of all five {X.trimmed5.mean():.3f} vs best single model ({best}) {X[best].mean():.3f}: "
          f"difference {X.e.mean():+.3f} [{elo:+.3f}, {ehi:+.3f}], p={stats.wilcoxon(X.e).pvalue:.2f}")
    summ.append(dict(arm=arm, item="trimmed5_minus_best_single", method=best, value=X.e.mean(), lo=elo, hi=ehi,
                     p_cells=stats.wilcoxon(X.e).pvalue, n_cells=n))
    print("   Other combinations: " + ", ".join(f"{m} {X[m].mean():.3f}" for m in ["mean5", "median5"]) + "\n")

# Does removing spend change the combination advantage? Paired across runs, cell by cell.
A = R.pivot_table(index=["series", "origin"], columns="arm", values=["ens_trimmed", "sel_val", "catboost"])
dd = (A["ens_trimmed"]["no_spend"] - A["sel_val"]["no_spend"]) - (A["ens_trimmed"]["with_spend"] - A["sel_val"]["with_spend"])
tmp = dd.rename("dd").reset_index(); lo, hi = sboot(tmp, "dd")
print(f"Change in (trimmed minus per-series) from removing spend: {dd.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] "
      "(negative = the combination advantage grows without spend)")
cb = A["catboost"]["no_spend"] - A["catboost"]["with_spend"]
print(f"Change in CatBoost RelMAE from removing spend: {cb.mean():+.3f} (positive = worse without spend)")
summ.append(dict(arm="difference", item="change_in_trimmed_minus_perseries", value=dd.mean(), lo=lo, hi=hi))
print(f"Wilcoxon test of that change, cell by cell: p={stats.wilcoxon(dd).pvalue:.2f}")

# ---- further detail reported in Supplementary Appendix C.15 ----
Wc = R[R.arm == "with_spend"].set_index(["series", "origin"]).sort_index()
Nc = R[R.arm == "no_spend"].set_index(["series", "origin"]).sort_index()
DET = ["catboost", "bayesianpymc", "prophet", "sarimax", "neuralprophet",
       "ens_trimmed", "trimmed5", "median5", "mean5", "sel_val"]
ch = Nc[DET] - Wc[DET]
print("\nPer method (without minus with spend):")
print(pd.DataFrame({"with": Wc[DET].mean(), "without": Nc[DET].mean(), "mean_change": ch.mean(),
                    "median_change": ch.median(), "share_cells_worse": (ch > 0).mean(),
                    "best_share_with": Wc._best.value_counts(normalize=True).reindex(DET),
                    "best_share_without": Nc._best.value_counts(normalize=True).reindex(DET)}).round(3).to_string())
corp = pd.read_csv(ROOT / "data" / "corpus_99_series.csv", usecols=["SERIES_ID", "ORGANISATION_ID"]).drop_duplicates()
ORG = corp.assign(s=corp.SERIES_ID.str[:10]).set_index("s").ORGANISATION_ID
TER = pd.read_csv(ROOT / "data" / "covfree_subset.csv").set_index("series").tercile
for X, lab in ((Wc, "with spend"), (Nc, "without spend")):
    d_ = X.ens_trimmed - X.sel_val
    so = d_.groupby(level=0).mean(); og = so.groupby(ORG.reindex(so.index).values).mean()
    orc = X[BASE].min(axis=1); top = X[BASE].mean().sort_values()
    byt = d_.groupby(TER.reindex(d_.index.get_level_values(0)).values).agg(["mean", "size"])
    print(f"{lab}: organisations {int((og < 0).sum())}/{len(og)} (p={stats.wilcoxon(og).pvalue:.1e}); "
          f"mean regret trimmed {(X.ens_trimmed - orc).mean():.3f}, per-series {(X.sel_val - orc).mean():.3f}; "
          f"best model {top.index[0]}, lead over second {top.iloc[1] - top.iloc[0]:.3f}; "
          f"by tercile {byt['mean'].round(4).to_dict()} (cells {byt['size'].to_dict()})")

U = pd.read_csv(RESULTS / "univariate_benchmarks.csv").set_index(["series", "origin"]).loc[Nc.index]
print("Univariate benchmarks (no covariates) on the same cells: " +
      ", ".join(f"{m} {U[m].mean():.3f} (median {U[m].median():.3f})" for m in U.columns) +
      " | without spend: " + ", ".join(f"{m} {Nc[m].mean():.3f} (median {Nc[m].median():.3f})"
                                      for m in ["prophet", "sarimax", "neuralprophet", "catboost", "ens_trimmed"]))

pd.DataFrame(summ).to_csv(RESULTS / "covfree_summary.csv", index=False)
print("\nwrote results/covfree_percell.csv and results/covfree_summary.csv")
