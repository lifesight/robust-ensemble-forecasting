"""Pooled selection under different evidence, a base-rate rule, combinations of model
subsets, and baselines for the ranking diagnostics. Everything is computed from the
deposited forecasts and validation losses; nothing is refitted.

1. Accumulating (real-time) portfolio selection with four kinds of pooled evidence: mean
   tuned validation MAPE (the paper's rule), mean log validation MAPE, mean validation rank,
   and mean test RelMAE of the cells whose test windows had ended by the decision date.
   For each, the switching rule (pooled winner if its lead exceeds k series-clustered
   standard errors, otherwise the trimmed mean).
2. A base-rate rule after Petropoulos, Spiliotis and Panagiotelis (2023): a contingency
   table of (validation-selected model, test-best model) over reference cells revises the
   per-series choice; precision-select and precision-average, with reference cells either
   those whose test windows had ended by the decision date (real time) or all cells of other
   organisations (full panel).
3. Combination against per-series selection for every subset of two or more base models.
4. Baselines for the ranking diagnostics: validation-test rank correlation across
   different series, rank correlations on RelMAE, and the autocorrelation of weekly errors.

Outputs: results/selection_criteria.csv, results/model_subsets.csv and a console report.
"""
import sys, os as _os, itertools
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import CORPUS, FORECASTS, RESULTS, VALIDATION_SUMMARY
import numpy as np, pandas as pd
from scipy import stats

BASE = ["sarimax", "bayesianpymc", "prophet", "neuralprophet", "catboost"]
L = pd.read_csv(RESULTS / "percell_test_metrics_v2.csv", index_col=[0, 1])
CELLS = list(L.index); n = len(CELLS)
vs = pd.read_csv(VALIDATION_SUMMARY)
VAL = vs[vs.model.isin(BASE)].pivot_table(index=["series", "origin"], columns="model", values="val_mape").loc[CELLS, BASE]
TMAPE = vs[vs.model.isin(BASE)].pivot_table(index=["series", "origin"], columns="model", values="mape").loc[CELLS, BASE]
BND = pd.read_csv(RESULTS / "cell_split_boundaries.csv").set_index(["series", "origin"]).loc[CELLS]
VEND = pd.to_datetime(BND.validation_end).to_numpy(); TEND = pd.to_datetime(BND.test_end).to_numpy()
corp = pd.read_csv(CORPUS); corp["s10"] = corp.SERIES_ID.str[:10]
ORG = corp.drop_duplicates("s10").set_index("s10").ORGANISATION_ID
SER = np.array([s for s, _ in CELLS]); ORGS = np.array([ORG[s] for s in SER])
V = VAL.to_numpy(); T = L[BASE].to_numpy(); TRIM = L.ens_trimmed.to_numpy(); SEL = L.sel_val.to_numpy()
PICK = V.argmin(1); BEST = T.argmin(1)


def wilc(d):
    return stats.wilcoxon(d).pvalue


def series_level(d):
    return pd.Series(d).groupby(SER).mean()


def sboot(d, B=4000, seed=0):
    """Series-clustered bootstrap 95% interval for the mean of a per-cell difference."""
    g = pd.Series(d).groupby(SER).agg(["sum", "count"]); rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(B, len(g)))
    m = g["sum"].to_numpy()[idx].sum(1) / g["count"].to_numpy()[idx].sum(1)
    return np.percentile(m, [2.5, 97.5])


def org_level(d):
    sd = series_level(d); return sd.groupby(pd.Series([ORG[x] for x in sd.index], index=sd.index)).mean()


def report(name, acc, extra=""):
    d = TRIM - acc; sd = series_level(d); od = org_level(d); lo, hi = sboot(d)
    print(f"  {name:44s} mean {acc.mean():.3f} | trimmed minus rule {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], trimmed better in "
          f"{(d < 0).sum()}/{n} cells (p={wilc(d):.1e}), {(sd < 0).sum()}/{len(sd)} series (p={wilc(sd):.1e}), "
          f"{(od < 0).sum()}/{len(od)} organisations (p={wilc(od):.2f}){extra}")
    return dict(rule=name, mean=acc.mean(), trimmed_minus_rule=d.mean(), lo=lo, hi=hi, cells_trimmed_better=int((d < 0).sum()),
                p_cells=wilc(d), series_trimmed_better=int((sd < 0).sum()), p_series=wilc(sd),
                orgs_trimmed_better=int((od < 0).sum()), p_orgs=wilc(od))


rows = []
# ------------------------------------------------------------------ 1. pooled evidence
print("=== 1. ACCUMULATING PORTFOLIO SELECTION BY KIND OF POOLED EVIDENCE ===")
LOGV = np.log(V); RANK = VAL.rank(axis=1).to_numpy()
crit = {"mean tuned validation MAPE (paper)": (V, VEND), "mean log validation MAPE": (LOGV, VEND),
        "mean validation rank": (RANK, VEND), "mean test RelMAE of completed windows": (T, TEND)}
for name, (score, ends) in crit.items():
    pick, z, has = [], [], []
    for i in range(n):
        p = np.where(ends <= VEND[i])[0]
        if len(p) == 0:                                   # nothing completed yet: fall back to per-series
            pick.append(PICK[i]); z.append(-np.inf); has.append(False); continue
        o = np.argsort(score[p].mean(0)); lead, run = o[0], o[1]; pick.append(lead); has.append(True)
        dd = pd.Series(score[p, run] - score[p, lead]).groupby(SER[p]).mean()
        z.append(dd.mean() / (dd.std(ddof=1) / np.sqrt(len(dd))) if len(dd) > 1 else -np.inf)
    pick = np.array(pick); z = np.array(z); has = np.array(has)
    acc = T[np.arange(n), pick]
    full = np.argmax([(ends <= v).sum() for v in VEND])
    extra = (f"; CatBoost chosen in {(pick[has] == 4).sum()}/{has.sum()} cells with a pool; "
             f"lead with the largest pool {z[full]:.2f} SE, largest lead {z[np.isfinite(z)].max():.2f} SE")
    r = report(name, acc, extra); r.update(catboost_share=(pick[has] == 4).mean(), cells_with_pool=int(has.sum()),
                                           lead_full_pool_se=z[full])
    for k in (1, 2, 3):
        sw = np.where(z > k, acc, TRIM)
        r[f"switch_k{k}_mean"] = sw.mean(); r[f"switch_k{k}_cells"] = int((z > k).sum())
    print(f"      switching rule: " + ", ".join(f"k={k}: {r[f'switch_k{k}_mean']:.3f} ({r[f'switch_k{k}_cells']} cells switch)" for k in (1, 2, 3)))
    vpool = np.array([(VEND <= v).sum() for v in VEND])          # validation pool size, as in Table 2
    grp = pd.cut(vpool, [0, 49, 149, 10**6], labels=["<50", "50-149", ">=150"])
    sh = pd.Series(z > 2).groupby(grp, observed=True).mean()
    print("      share of decisions with lead > 2 SE, by validation pool size: " + ", ".join(f"{g_} {v_:.0%}" for g_, v_ in sh.items()))
    rows.append(r)

print("  Completed test windows, dropping the earliest completed windows from every pool:")
order = np.argsort(TEND)
for drop in (5, 10):
    excl = set(order[:drop]); pick = []
    for i in range(n):
        p = [j for j in np.where(TEND <= VEND[i])[0] if j not in excl]
        if p: pick.append(T[p].mean(0).argmin())
    pick = np.array(pick); print(f"    drop {drop:2d}: CatBoost in {(pick == 4).sum()}/{len(pick)} decisions with a pool")

# ------------------------------------------------------------------ 2. base-rate rule
print("\n=== 2. BASE-RATE RULE (Petropoulos, Spiliotis and Panagiotelis, 2023) ===")
K = len(BASE)


def base_rate(ref_idx, i):
    """Precision weights p(correct = k | selected = PICK[i]) from the reference cells."""
    W = np.zeros((K, K))
    for j in ref_idx:
        W[PICK[j], BEST[j]] += 1
    row = W[PICK[i]]
    return row / row.sum() if row.sum() > 0 else None


for label, refs in [("real time (completed test windows)", lambda i: np.where(TEND <= VEND[i])[0]),
                    ("full panel (other organisations)", lambda i: np.where(ORGS != ORGS[i])[0])]:
    sel, avg, nofb = [], [], 0
    for i in range(n):
        w = base_rate(refs(i), i)
        if w is None:                                     # no reference cell with this selected model
            sel.append(T[i, PICK[i]]); avg.append(T[i, PICK[i]]); nofb += 1; continue
        sel.append(T[i, w.argmax()])
        s, k_ = CELLS[i]; d = pd.read_csv(FORECASTS / f"{s}_origin{k_}.csv"); y = d.actual.to_numpy(float)
        P = np.column_stack([np.clip(d[f"{m}__yhat"].to_numpy(float), 0, None) for m in BASE])
        avg.append(np.mean(np.abs(y - P @ w)) / np.mean(np.abs(y - d.naive.to_numpy(float))))
    rows.append(report(f"precision-select, {label}", np.array(sel)))
    rows.append(report(f"precision-average, {label}", np.array(avg), f"; fallback to per-series in {nofb} cells"))

# Post hoc: weight the five forecasts by how often each model was best in completed test windows,
# ignoring the series' own validation winner (compare precision-average, real time).
ws, br = [], []
for i in range(n):
    p = np.where(TEND <= VEND[i])[0]
    s, k_ = CELLS[i]; d = pd.read_csv(FORECASTS / f"{s}_origin{k_}.csv"); y = d.actual.to_numpy(float)
    P = np.column_stack([np.clip(d[f"{m}__yhat"].to_numpy(float), 0, None) for m in BASE])
    nm = np.mean(np.abs(y - d.naive.to_numpy(float)))
    if len(p) == 0:
        ws.append(T[i, PICK[i]]); br.append(T[i, PICK[i]]); continue
    ws.append(np.mean(np.abs(y - P @ (np.bincount(BEST[p], minlength=K) / len(p)))) / nm)
    w = base_rate(p, i); br.append(T[i, PICK[i]] if w is None else np.mean(np.abs(y - P @ w)) / nm)
ws, br = np.array(ws), np.array(br)
mean_w = np.mean([np.bincount(BEST[np.where(TEND <= VEND[i])[0]], minlength=K) / (TEND <= VEND[i]).sum()
                  for i in range(n) if (TEND <= VEND[i]).sum() > 0], 0)
print("\n  Post hoc: pooled win-share weights (average weights " + ", ".join(f"{m} {w_:.2f}" for m, w_ in zip(BASE, mean_w)) + ")")
rows.append(report("pooled win-share weights (post hoc)", ws))
dd = br - ws; sd_ = series_level(dd); od_ = org_level(dd); lo, hi = sboot(dd)
print(f"  base-rate weights minus win-share weights {dd.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]; win-share better in "
      f"{(dd > 0).sum()}/{n} cells (p={wilc(dd):.2f}), {(sd_ > 0).sum()}/{len(sd_)} series (p={wilc(sd_):.3f}), "
      f"{(od_ > 0).sum()}/{len(od_)} organisations (p={wilc(od_):.3f})")

pd.DataFrame(rows).to_csv(RESULTS / "selection_criteria.csv", index=False)

# ------------------------------------------------------------------ 3. subsets of models
print("\n=== 3. COMBINATION AGAINST PER-SERIES SELECTION FOR EVERY SUBSET OF TWO OR MORE MODELS ===")
Y = {}
for s, k in CELLS:
    d = pd.read_csv(FORECASTS / f"{s}_origin{k}.csv")
    Y[(s, k)] = (d.actual.to_numpy(float), np.mean(np.abs(d.actual - d.naive)),
                 np.column_stack([np.clip(d[f"{m}__yhat"].to_numpy(float), 0, None) for m in BASE]))
sub = []
for r_ in range(2, 6):
    for S in itertools.combinations(range(K), r_):
        comb, sel = [], []
        for i, c in enumerate(CELLS):
            y, nm, P = Y[c]; X = np.sort(P[:, S], 1)
            f = X[:, 1:-1].mean(1) if r_ >= 3 else X.mean(1)       # trimmed mean; mean for pairs
            comb.append(np.mean(np.abs(y - f)) / nm)
            sel.append(T[i, S[int(np.argmin(V[i, list(S)]))]])
        comb, sel = np.array(comb), np.array(sel)
        sub.append(dict(models="+".join(BASE[j] for j in S), size=r_, has_catboost=4 in S,
                        combination=comb.mean(), per_series=sel.mean(), catboost=T[:, 4].mean(),
                        combination_beats_per_series=comb.mean() < sel.mean(),
                        combination_beats_catboost=comb.mean() < T[:, 4].mean()))
SB = pd.DataFrame(sub); SB.to_csv(RESULTS / "model_subsets.csv", index=False)
cb = SB[SB.has_catboost]
print(f"  {len(SB)} subsets: combination beats per-series selection in {SB.combination_beats_per_series.sum()}; "
      f"of the {len(cb)} subsets containing CatBoost, combination beats CatBoost alone in {cb.combination_beats_catboost.sum()}")
print(f"  the exception: " + ", ".join(SB[~SB.combination_beats_per_series].models))
print("  closest to CatBoost among subsets containing it: " +
      ", ".join(f"{r.models} {r.combination:.4f}" for r in cb.sort_values("combination").head(6).itertuples()) +
      f" (CatBoost {T[:, 4].mean():.4f})")

# ------------------------------------------------------------------ 4. ranking baselines
print("\n=== 4. BASELINES FOR THE RANKING DIAGNOSTICS ===")
rho_within = np.array([stats.spearmanr(V[i], TMAPE.iloc[i]).statistic for i in range(n)])
TM = TMAPE.to_numpy(); acc_, cnt = 0.0, 0
for i in range(n):
    for j in range(n):
        if SER[i] != SER[j]:
            r = stats.spearmanr(V[i], TM[j]).statistic
            if np.isfinite(r): acc_ += r; cnt += 1
print(f"  validation-test rank correlation (MAPE): within cell {np.nanmean(rho_within):.3f}; "
      f"validation of one series against test of a different series {acc_ / cnt:.3f} ({cnt} pairs)")
rho_rel = np.array([stats.spearmanr(V[i], T[i]).statistic for i in range(n)])
idx = {c: i for i, c in enumerate(CELLS)}
adj = lambda M: np.nanmean([stats.spearmanr(M[idx[(s, k)]], M[idx[(s, k + 1)]]).statistic
                            for (s, k) in CELLS if (s, k + 1) in idx])
print(f"  within-cell validation MAPE against test RelMAE: {np.nanmean(rho_rel):.3f}")
print(f"  adjacent origins, test ranking: MAPE {adj(TM):.3f}, RelMAE {adj(T):.3f}")
# Lag-1 correlation of a model's weekly mean errors within a test window, (a) keeping the window's
# level error (uncentred: shared level error counts) and (b) after removing the window's mean error.
unc, cen = [], []
for s, k in CELLS:
    d = pd.read_csv(FORECASTS / f"{s}_origin{k}.csv"); t = np.arange(len(d)) // 7
    full = (pd.Series(t).value_counts().sort_index() == 7).to_numpy()      # complete weeks only
    nm = np.mean(np.abs(d.actual - d.naive))
    for m in BASE:
        e = (pd.Series((d[f"{m}__yhat"].clip(lower=0).to_numpy() - d.actual.to_numpy()) / nm).groupby(t).mean()
             .to_numpy()[full])
        if len(e) > 3:
            a, b = e[:-1], e[1:]
            unc.append(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))
            a, b = a - e.mean(), b - e.mean()
            cen.append(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))
print(f"  lag-1 correlation of weekly mean errors, averaged over models and cells: {np.nanmean(unc):.2f} keeping "
      f"each window's level error, {np.nanmean(cen):.2f} after removing it")
