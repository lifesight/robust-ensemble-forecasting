"""Extended comparison: the sixteen-method leaderboard and the checks built on it.

Everything here is computed from the deposited forecasts and validation losses;
nothing is refitted. Outputs:

  results/percell_test_metrics_v2.csv  per-cell RelMAE of the 16 ranked methods
                                        (Theta removed; no-validation combinations,
                                        accumulating selection, FFORMA and FFORMS added)
  results/leaderboard_v2.csv           Table 1 of the paper
  results/pairwise_v2.csv              Wilcoxon tests against the trimmed mean
  results/mcs_v2.csv                   Model Confidence Set p-values
  results/untuned_selection.csv        selection rules re-run on untuned validation losses
  results/tuning_gap.csv               tuned vs untuned validation MAPE on the same window
  results/switching_rule.csv           switching rule by threshold
  results/pool_curve.csv               smoothed trimmed-minus-accumulating curve

and a console report of the remaining checks (reliability of the test ranking,
hit rates against chance, regret, calendar periods, cells without a broken member,
alternative benchmarks). Needs results/fforma_percell.csv (code/supp_fforma.py).
"""

import sys, os as _os
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import CORPUS, FORECASTS, RESULTS, VALIDATION_SUMMARY

import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import studentized_range
import statsmodels.api as sm

BASE = ["sarimax", "bayesianpymc", "prophet", "neuralprophet", "catboost"]
REF = "ens_trimmed"
# The Holm family is the original set of primary comparisons (Theta removed).
HOLM = ["ens_wtd", "ens_mean", "ens_screened", "catboost", "sel_val",
        "bayesianpymc", "neuralprophet", "prophet", "sarimax"]
RANKED = BASE + ["sel_val", "acc_sel", "ens_trimmed", "ens_mean", "ens_wtd", "ens_screened",
                 "trimmed5", "mean5", "median5", "fforma", "fforms"]
GRID = {"prophet": 6, "catboost": 18, "sarimax": 6, "neuralprophet": 6, "bayesianpymc": 4}


# ---------------------------------------------------------------- loading ----------
pc = pd.read_csv(RESULTS / "percell_test_metrics.csv").pivot_table(
    index=["series", "origin"], columns="method", values="skill")
CELLS = list(pc.index)
vs = pd.read_csv(VALIDATION_SUMMARY)
VAL = vs[vs.model.isin(BASE)].pivot_table(index=["series", "origin"], columns="model",
                                          values="val_mape")[BASE].loc[CELLS]
TMAPE = vs[vs.model.isin(BASE)].pivot_table(index=["series", "origin"], columns="model",
                                            values="mape")[BASE].loc[CELLS]
BND = pd.read_csv(RESULTS / "cell_split_boundaries.csv").set_index(["series", "origin"]).loc[CELLS]
corp = pd.read_csv(CORPUS); corp["s10"] = corp.SERIES_ID.str[:10]
ORG = corp.drop_duplicates("s10").set_index("s10").ORGANISATION_ID
SER = np.array([s for s, _ in CELLS]); ORGS = np.array([ORG[s] for s in SER])

Y = {}
for s, k in CELLS:
    d = pd.read_csv(FORECASTS / f"{s}_origin{k}.csv")
    P = np.clip(np.column_stack([d[f"{m}__yhat"].to_numpy(float) for m in BASE]), 0.0, None)
    Y[(s, k)] = dict(ds=pd.to_datetime(d.ds), y=d.actual.to_numpy(float),
                     nv=d.naive.to_numpy(float), P=P)


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def rel(key, f):
    c = Y[key]
    return mae(c["y"], f) / mae(c["y"], c["nv"])


def members(loss):
    """Family de-duplication: the better of Prophet and NeuralProphet by the given loss."""
    pf = "prophet" if loss["prophet"] <= loss["neuralprophet"] else "neuralprophet"
    return [pf, "catboost", "sarimax", "bayesianpymc"]


def cols(ms):
    return [BASE.index(m) for m in ms]


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(run, 1.0)
    return adj


def rank_biserial(d):
    d = d[d != 0]; r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def series_boot(values, fn, B=4000, seed=0):
    rng = np.random.default_rng(seed); u, inv = np.unique(SER, return_inverse=True)
    mem = [np.where(inv == i)[0] for i in range(len(u))]
    out = np.empty(B)
    for b in range(B):
        idx = np.concatenate([mem[i] for i in rng.integers(0, len(u), len(u))])
        out[b] = fn(values[idx])
    return out


# ---------------------------------------------------------------- methods ----------
L = pd.DataFrame(index=pd.MultiIndex.from_tuples(CELLS, names=["series", "origin"]))
for m in BASE + ["sel_val", "ens_trimmed", "ens_mean", "ens_wtd", "ens_screened"]:
    L[m] = pc.loc[CELLS, m].values
L["trimmed5"] = [rel(c, np.sort(Y[c]["P"], 1)[:, 1:-1].mean(1)) for c in CELLS]
L["mean5"] = [rel(c, Y[c]["P"].mean(1)) for c in CELLS]
L["median5"] = [rel(c, np.median(Y[c]["P"], 1)) for c in CELLS]
ff = pd.read_csv(RESULTS / "fforma_percell.csv").set_index(["series", "origin"]).loc[CELLS]
L["fforma"] = ff.fforma.values; L["fforms"] = ff.fforms.values

# accumulating selection and the switching rule
vend = pd.to_datetime(BND.validation_end).to_numpy(); V = VAL.to_numpy()
acc, pool, gap, gse, leader = [], [], [], [], []
for i in range(len(CELLS)):
    p = np.where(vend <= vend[i])[0]; pool.append(len(p))
    mv = V[p].mean(0); o = np.argsort(mv); lead, run = o[0], o[1]
    leader.append(BASE[lead]); acc.append(L.iloc[i][BASE[lead]])
    d = pd.Series(V[p, run] - V[p, lead]).groupby(SER[p]).mean()
    gap.append(d.mean()); gse.append(d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.inf)
L["acc_sel"] = acc; L["pool"] = pool; L["acc_pick"] = leader
L["pool_gap"] = gap; L["pool_gap_se"] = gse
SW = {}
for k in (1, 2, 3):
    use = np.array(gap) > k * np.array(gse)
    SW[k] = np.where(use, L.acc_sel, L.ens_trimmed); L[f"switch_k{k}"] = SW[k]
orc = L[BASE].min(axis=1)
L.to_csv(RESULTS / "percell_test_metrics_v2.csv")

# ---------------------------------------------------------------- Table 1 ----------
X = L[RANKED]
rank = X.rank(axis=1)
lb = pd.DataFrame({
    "mean": X.mean(), "geomean": np.exp(np.log(X.clip(lower=1e-9)).mean()), "median": X.median(),
    "p90": X.quantile(.9), "p95": X.quantile(.95), "p99": X.quantile(.99), "max": X.max(),
    "beats_naive": (X < 1).mean(), "regret_mean": X.sub(orc, axis=0).mean(),
    "regret_max": X.sub(orc, axis=0).max(), "avg_rank": rank.mean()})
sb = X.groupby(level=0).mean(); rng = np.random.default_rng(0)
boot = sb.values[rng.integers(0, len(sb), size=(10000, len(sb)))].mean(1)
lb["lo"], lb["hi"] = np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)
geo_ci = {m: np.exp(np.percentile(series_boot(np.log(X[m].values), np.mean), [2.5, 97.5]))
          for m in RANKED}
lb["geo_lo"] = [geo_ci[m][0] for m in lb.index]; lb["geo_hi"] = [geo_ci[m][1] for m in lb.index]
lb = lb.sort_values("geomean")
lb.to_csv(RESULTS / "leaderboard_v2.csv")
pd.set_option("display.width", 220)
print("=== TABLE 1 (16 ranked methods, 293 cells) ===")
print(lb.round(3).to_string())
# Rank shares with each tie split half and half across the two neighbouring
# ranks, the same convention as Figure 6 (figure06.py).
_k = len(RANKED); _frac = np.zeros((_k, _k))
for _j, _m in enumerate(RANKED):
    for _v in rank[_m].values:
        _lo, _hi = int(np.floor(_v)), int(np.ceil(_v))
        if _lo == _hi:
            _frac[_j, _lo - 1] += 1.0
        else:
            _frac[_j, _lo - 1] += 0.5; _frac[_j, _hi - 1] += 0.5
_frac /= len(rank)
print("rank-1 share / share in bottom three (ties split as in Figure 6):")
print(pd.DataFrame({"rank1": _frac[:, 0], "bottom3": _frac[:, -3:].sum(1)},
                   index=RANKED).round(3).loc[lb.index].to_string())

# ---------------------------------------------------------------- Friedman / Nemenyi
Rser = rank.groupby(level=0).mean(); k = len(RANKED)
chi, pf = stats.friedmanchisquare(*[Rser[m] for m in RANKED])
q = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
cd_ser = q * np.sqrt(k * (k + 1) / (6 * len(Rser))); cd_cell = q * np.sqrt(k * (k + 1) / (6 * len(X)))
ar = Rser.mean().sort_values()
print(f"\n=== FRIEDMAN on series-averaged ranks (k={k}, N={len(Rser)}): chi2 {chi:.1f}, p {pf:.1g}; "
      f"Nemenyi CD {cd_ser:.2f} (cell-level CD {cd_cell:.2f})")
print(ar.round(2).to_string())
for m in ["sel_val", "acc_sel", "catboost", "fforma", "median5", "trimmed5", "mean5"]:
    print(f"  rank gap {m} - trimmed {ar[m]-ar[REF]:+.2f}  {'separable' if abs(ar[m]-ar[REF]) > cd_ser else 'not separable'}")
print("  smallest separable gap from per-series selection:",
      {m: round(ar["sel_val"] - ar[m], 2) for m in ar.index if ar["sel_val"] - ar[m] > cd_ser})

# ---------------------------------------------------------------- pairwise ---------
rows = []
for m in [c for c in RANKED if c != REF]:
    d = (L[REF] - L[m]).values; dz = np.where(np.abs(d) > 1e-9, d, 0.0)
    s_ = pd.Series(dz).groupby(SER).mean(); o_ = pd.Series(dz).groupby(ORGS).mean()
    rows.append(dict(method=m, family="holm" if m in HOLM else "supporting",
                     mean_diff=d.mean(), cells_wins=int((dz < 0).sum()), p_raw=stats.wilcoxon(dz).pvalue,
                     rank_biserial=-rank_biserial(dz),
                     series_wins=int((s_ < 0).sum()), series_p=stats.wilcoxon(s_).pvalue,
                     orgs_wins=int((o_ < 0).sum()), orgs_p=stats.wilcoxon(o_).pvalue))
PW = pd.DataFrame(rows).set_index("method")
PW["p_holm"] = np.nan
PW.loc[HOLM, "p_holm"] = holm(PW.loc[HOLM, "p_raw"].values)
PW.to_csv(RESULTS / "pairwise_v2.csv")
print("\n=== PAIRWISE vs trimmed mean (wins = cells where the trimmed mean is better; "
      "Holm over the nine original comparisons) ===")
print(PW.round(4).to_string())

# ---------------------------------------------------------------- MCS --------------
def mcs(df, B=4000, seed=0):
    U = df.groupby(level=0).mean(); Xs = U.to_numpy(); n, m = Xs.shape
    idx = np.random.default_rng(seed).integers(0, n, size=(B, n)); Xb = Xs[idx].mean(1)
    xbar = Xs.mean(0); alive = list(range(m)); pv = {}; run = 0.0
    while len(alive) > 1:
        a = np.array(alive); d = xbar[a] - xbar[a].mean(); db = Xb[:, a] - Xb[:, a].mean(1, keepdims=True)
        var = ((db - d) ** 2).mean(0); t = d / np.sqrt(var)
        p = (((db - d) / np.sqrt(var)).max(1) >= t.max()).mean(); run = max(run, p)
        w = a[int(np.argmax(t))]; pv[df.columns[w]] = run; alive.remove(w)
    pv[df.columns[alive[0]]] = 1.0
    return pd.Series(pv)
M = mcs(L[RANKED]).sort_values(ascending=False)
M.to_csv(RESULTS / "mcs_v2.csv", header=["mcs_p"])
print("\n=== MODEL CONFIDENCE SET (series level, T_max, 4,000 resamples) ===")
print(M.round(3).to_string())

# ---------------------------------------------------------------- untuned criterion
ix = {c: i for i, c in enumerate(CELLS)}
SUB = [c for c in CELLS if c[1] > 0 and (c[0], c[1] - 1) in ix]
def lag_loss(c, kind):
    p = (c[0], c[1] - 1); y = Y[p]["y"]
    if kind == "rel":
        return {m: rel(p, Y[p]["P"][:, i]) for i, m in enumerate(BASE)}
    return {m: float(np.mean(np.abs(y - Y[p]["P"][:, i]) / y)) for i, m in enumerate(BASE)}
TR = {c: {m: rel(c, Y[c]["P"][:, i]) for i, m in enumerate(BASE)} for c in SUB}
CRIT = {"tuned validation MAPE": {c: dict(VAL.loc[c]) for c in SUB},
        "untuned MAPE": {c: lag_loss(c, "mape") for c in SUB},
        "untuned RelMAE": {c: lag_loss(c, "rel") for c in SUB}}
urows = []
for lab, cr in CRIT.items():
    g = pd.DataFrame([cr[c] for c in SUB]).mean().idxmin()
    tm, wt, rho, hit = [], [], [], []
    for c in SUB:
        ms = members(cr[c]); Mx = Y[c]["P"][:, cols(ms)]
        tm.append(rel(c, np.sort(Mx, 1)[:, 1:-1].mean(1)))
        w = np.array([1 / max(cr[c][m], 1e-9) for m in ms]); wt.append(rel(c, Mx @ (w / w.sum())))
        rho.append(stats.spearmanr([cr[c][m] for m in BASE], [TR[c][m] for m in BASE]).statistic)
        hit.append(min(cr[c], key=cr[c].get) == min(TR[c], key=TR[c].get))
    urows.append(dict(criterion=lab, per_series=np.mean([TR[c][min(cr[c], key=cr[c].get)] for c in SUB]),
                      portfolio_pick=g, portfolio=np.mean([TR[c][g] for c in SUB]),
                      trimmed=np.mean(tm), weighted=np.mean(wt), rho_vs_test_relmae=np.mean(rho),
                      hit_rate=np.mean(hit)))
UT = pd.DataFrame(urows).set_index("criterion")
UT["median5_same_cells"] = L.loc[SUB, "median5"].mean()
UT.to_csv(RESULTS / "untuned_selection.csv")
print(f"\n=== SELECTION ON UNTUNED VALIDATION LOSSES ({len(SUB)} cells at origins 2 and 3) ===")
print(UT.round(3).to_string())
ps = {lab: np.array([TR[c][min(cr[c], key=cr[c].get)] for c in SUB]) for lab, cr in CRIT.items()}
tmu = np.array([rel(c, np.sort(Y[c]["P"][:, cols(members(CRIT['untuned RelMAE'][c]))], 1)[:, 1:-1].mean(1)) for c in SUB])
d = tmu - ps["untuned RelMAE"]          # trimmed minus competitor, as in the paper
print(f"  untuned RelMAE: trimmed minus per-series {d.mean():+.3f}, trimmed better in {(d<0).sum()}/{len(d)} cells, "
      f"p={stats.wilcoxon(d).pvalue:.1e}")

TG = pd.DataFrame({m: [CRIT["untuned MAPE"][c][m] - CRIT["tuned validation MAPE"][c][m] for c in SUB] for m in BASE})
tg = pd.DataFrame({"grid_size": [GRID[m] for m in BASE],
                   "tuned_mape": [np.mean([CRIT["tuned validation MAPE"][c][m] for c in SUB]) for m in BASE],
                   "untuned_mape": [np.mean([CRIT["untuned MAPE"][c][m] for c in SUB]) for m in BASE],
                   "mean_gap": TG.mean().values, "median_gap": TG.median().values,
                   "val_mape_all": VAL[BASE].mean().values, "test_mape_all": TMAPE[BASE].mean().values},
                  index=BASE)
tg.to_csv(RESULTS / "tuning_gap.csv")
print("\n=== TUNING GAP: untuned minus tuned validation MAPE on the same window ===")
print(tg.round(3).to_string())

# ---------------------------------------------------------------- switching rule ---
srows = []
for k_ in (1, 2, 3):
    use = np.array(gap) > k_ * np.array(gse)
    srows.append(dict(k=k_, cells_using_pooled_winner=int(use.sum()), mean=L[f"switch_k{k_}"].mean()))
SWT = pd.DataFrame(srows).set_index("k"); SWT.to_csv(RESULTS / "switching_rule.csv")
print("\n=== SWITCHING RULE: pooled winner if its validation lead > k clustered SEs, else trimmed mean ===")
print(SWT.round(3).to_string())
print(f"  largest lead in SE units across decision dates: {np.max(np.array(gap)/np.array(gse)):.2f}")

# ---------------------------------------------------------------- pool curve -------
# Sign convention as elsewhere in the paper: trimmed mean minus competitor (negative favours the trimmed mean).
lo = sm.nonparametric.lowess((L.ens_trimmed - L.acc_sel).values, L.pool.values, frac=0.4)
pd.DataFrame(lo, columns=["pool", "smoothed_trimmed_minus_acc"]).to_csv(RESULTS / "pool_curve.csv", index=False)
print("\n=== LOWESS of trimmed mean minus accumulating selection ===")
for qq in [10, 50, 100, 150, 200, 290]:
    j = np.argmin(np.abs(lo[:, 0] - qq)); print(f"  pool {qq:3d}: {lo[j,1]:+.3f}")
print(f"  maximum of the curve (closest to zero): {lo[:,1].max():+.3f}")

# ---------------------------------------------------------------- reliability ------
def halves(c, how):
    y, P = Y[c]["y"], Y[c]["P"]; t = np.arange(len(y))
    g = (t // 7) % 2 == 0 if how == "odd/even weeks" else t < len(y) // 2
    a = [mae(y[g], P[g, i]) for i in range(5)]; b = [mae(y[~g], P[~g, i]) for i in range(5)]
    return stats.spearmanr(a, b).statistic
print("\n=== RELIABILITY OF THE TEST-WINDOW RANKING ===")
for how in ["odd/even weeks", "first/second half"]:
    r = pd.Series([halves(c, how) for c in CELLS], index=L.index).fillna(0)
    bs = series_boot(r.values, np.mean, B=4000)
    print(f"  split-half, {how:17s}: mean rho {r.mean():.3f} [{np.percentile(bs,2.5):.3f}, {np.percentile(bs,97.5):.3f}]")

# ---------------------------------------------------------------- hit rates, regret
best = L[BASE].idxmin(axis=1); pick = VAL.idxmin(axis=1)
h1 = int((best.values == pick.values).sum()); h2 = int((TMAPE.idxmin(axis=1).values == pick.values).sum())
hc = int((best == "catboost").sum())
print("\n=== HIT RATES vs 20% (exact binomial) ===")
print(f"  val MAPE -> test RelMAE {h1}/293 = {h1/293:.1%}, p={stats.binomtest(h1,293,.2).pvalue:.2f}")
print(f"  val MAPE -> test MAPE   {h2}/293 = {h2/293:.1%}, p={stats.binomtest(h2,293,.2).pvalue:.3f}")
print(f"  always CatBoost         {hc}/293 = {hc/293:.1%}, p={stats.binomtest(hc,293,.2).pvalue:.1e}")
reg = L.sel_val - orc; wrong = best.values != pick.values
print(f"  regret of per-series selection {reg.mean():.3f} (when wrong, {wrong.mean():.1%} of cells: {reg[wrong].mean():.3f})")

# ---------------------------------------------------------------- calendar periods -
ts = pd.to_datetime(BND.test_start)
per = pd.cut(ts, pd.to_datetime(["2000-01-01", "2022-01-01", "2023-01-01", "2030-01-01"]),
             labels=["before 2022", "2022", "2023-2024"])
T = L.assign(per=per.values).groupby("per", observed=True)[["ens_trimmed", "catboost", "acc_sel", "sel_val"]].mean()
T.insert(0, "cells", L.assign(per=per.values).groupby("per", observed=True).size())
print("\n=== BY CALENDAR YEAR OF THE TEST WINDOW'S START ===")
print(T.round(3).to_string())
for lab in ["2022", "2023-2024"]:
    k_ = (per == lab).to_numpy(); d = (L.catboost - L.ens_trimmed).to_numpy()[k_]
    rng = np.random.default_rng(0); u, inv = np.unique(SER[k_], return_inverse=True)
    mem = [np.where(inv == i)[0] for i in range(len(u))]
    bs = [d[np.concatenate([mem[i] for i in rng.integers(0, len(u), len(u))])].mean() for _ in range(4000)]
    print(f"  {lab}: CatBoost minus trimmed {d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}], "
          f"CatBoost better in {(d < 0).sum()}/{len(d)}, trimmed better in {(d > 0).sum()}, Wilcoxon p={stats.wilcoxon(d).pvalue:.3f}")

# ---------------------------------------------------------------- forecast errors in units
ae = {m: [] for m in ["ens_trimmed", "sel_val"]}; dem = []
pick = VAL.idxmin(axis=1)
for c in CELLS:
    P_, y = Y[c]["P"], Y[c]["y"]; fam = members(VAL.loc[c])
    tm = np.sort(P_[:, cols(fam)], 1)[:, 1:-1].mean(1)
    ae["ens_trimmed"].append(np.abs(y - tm).sum()); ae["sel_val"].append(np.abs(y - P_[:, BASE.index(pick[c])]).sum())
    dem.append(y.sum())
ae = {k: np.array(v) for k, v in ae.items()}; dem = np.array(dem)
assert np.allclose(ae["ens_trimmed"] / np.array([mae(Y[c]["y"], Y[c]["nv"]) * len(Y[c]["y"]) for c in CELLS]), L.ens_trimmed)
print("\n=== FORECAST ERRORS IN UNITS ===")
print(f"  total absolute error over all test windows: trimmed {ae['ens_trimmed'].sum():,.0f}, per-series {ae['sel_val'].sum():,.0f} "
      f"({100 * (1 - ae['ens_trimmed'].sum() / ae['sel_val'].sum()):.1f}% lower); total demand {dem.sum():,.0f}")
print(f"  median absolute error as a share of test-window demand: trimmed {np.median(ae['ens_trimmed'] / dem):.3f}, "
      f"per-series {np.median(ae['sel_val'] / dem):.3f}")

# ---------------------------------------------------------------- broken members ---
mx = L[BASE].max(axis=1)
print("\n=== CELLS WITHOUT A BROKEN MEMBER ===")
for thr in (2.0, 1.5):
    k_ = mx <= thr; d = (L.ens_trimmed - L.sel_val)[k_]
    print(f"  every member <= {thr}: {int(k_.sum())} cells | " +
          " ".join(f"{m} {L[m][k_].mean():.3f}" for m in ["ens_trimmed", "ens_mean", "mean5", "median5", "catboost", "sel_val"]) +
          f" | trimmed - per-series {d.mean():+.3f}, trimmed better in {(d<0).sum()}, p={stats.wilcoxon(d).pvalue:.1e}")

# ---------------------------------------------------------------- benchmarks -------
den = {"last week (paper)": [], "last week + drift": [], "4-week weekday profile": [], "lag 364": []}
for c in CELLS:
    s, k_ = c; h = corp[corp.s10 == s]; h = h.set_index(pd.to_datetime(h.DATE_DAY)).ALL_PURCHASES.astype(float)
    ds = pd.DatetimeIndex(Y[c]["ds"]); y = Y[c]["y"]
    den["last week (paper)"].append(mae(y, Y[c]["nv"]))
    ve = pd.Timestamp(BND.loc[c, "validation_end"]); last = h[(h.index > ve - pd.Timedelta(days=28)) & (h.index <= ve)]
    hv = h[h.index <= ve].to_numpy()                      # drift through the end of validation, as in analysis.py
    drift = (hv[-1] - hv[0]) / max(len(hv) - 1, 1)
    den["last week + drift"].append(mae(y, np.clip(np.asarray(Y[c]["nv"], float) + drift * (np.arange(len(y)) + 1), 0.0, None)))
    den["4-week weekday profile"].append(mae(y, last.groupby(last.index.dayofweek).mean().reindex(ds.dayofweek).to_numpy()))
    den["lag 364"].append(mae(y, h.reindex(ds - pd.Timedelta(days=364)).to_numpy()))
base_den = np.array(den["last week (paper)"])
print("\n=== ALTERNATIVE BENCHMARKS (mean RelMAE) ===")
for lab, dd in den.items():
    f = base_den / np.array(dd)
    print(f"  {lab:24s} " + " ".join(f"{m} {(L[m]*f).mean():.3f}" for m in ["ens_trimmed", "trimmed5", "median5", "catboost", "acc_sel", "sel_val"])
          + f" | benchmark MAE below last week in {(np.array(dd) < base_den).mean():.0%} of cells, median ratio {np.median(np.array(dd) / base_den):.2f}")

# ---------------------------------------------------------------- univariate benchmarks
# Written by supp_univariate.py (statsforecast AutoTheta / AutoARIMA / AutoETS, no covariates).
U = pd.read_csv(RESULTS / "univariate_benchmarks.csv").set_index(["series", "origin"]).reindex(L.index)
assert U.notna().all().all(), "univariate benchmarks missing for some cells"
print("\n=== UNIVARIATE BENCHMARKS (no covariates; 293 cells) ===")
for m in ["autotheta", "autoarima", "autoets"]:
    u = U[m]; d = u - L.ens_trimmed
    print(f"  {m:10s} mean {u.mean():.3f} geo {np.exp(np.log(u).mean()):.3f} median {u.median():.3f} "
          f"p90 {u.quantile(.9):.3f} max {u.max():.2f} beats {(u < 1).mean():.0%} | "
          f"trimmed better in {(d > 0).sum()}/293, p={stats.wilcoxon(d).pvalue:.1e}; "
          f"catboost better in {((u - L.catboost) > 0).sum()}/293")

# ---------------------------------------------------------------- in-text checks ---
# Figures quoted in the text that no table above prints. Print only; nothing is written.
print("\n=== IN-TEXT FIGURES ===")
raw = [mae(Y[c]["y"], pd.read_csv(FORECASTS / f"{c[0]}_origin{c[1]}.csv").prophet__yhat.to_numpy(float))
       / mae(Y[c]["y"], Y[c]["nv"]) for c in CELLS]
print(f"  Prophet mean RelMAE before clipping negative forecasts: {np.mean(raw):.3f} (after: {L.prophet.mean():.3f})")
for m in ["trimmed5", "median5", "mean5"]:
    d = L[m] - L.sel_val; s_ = pd.Series(d.values).groupby(SER).mean(); o_ = pd.Series(d.values).groupby(ORGS).mean()
    print(f"  {m} vs per-series selection: better in {(d<0).sum()}/293 cells (p={stats.wilcoxon(d).pvalue:.1e}), "
          f"{(s_<0).sum()}/99 series (p={stats.wilcoxon(s_).pvalue:.1e}), {(o_<0).sum()}/65 organisations (p={stats.wilcoxon(o_).pvalue:.1e})")
orc = L[BASE].min(axis=1)
for m in ["sel_val", "catboost"]:
    d = ((L.ens_trimmed - orc) - (L[m] - orc)).to_numpy(); est = d.mean()
    lo, hi = np.percentile(series_boot(d, np.mean), [2.5, 97.5])
    print(f"  mean regret, trimmed minus {m}: {est:+.3f} [{2*est-hi:+.3f}, {2*est-lo:+.3f}] (basic series bootstrap)")
k_ = L.ens_trimmed < orc
print(f"  trimmed mean more accurate than every base model: {int(k_.sum())} cells ({k_.mean():.1%})")
