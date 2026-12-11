"""Feature-based benchmarks: FFORMA (learned combination weights) and FFORMS
(learned model selection), evaluated on the same 293 cells as every other method.

Both methods learn, across series, how a cell's time-series features relate to
the validation losses of the five base models (Montero-Manso et al., 2020;
Talagala et al., 2023):

  features   the standard tsfeatures set (Hyndman et al.), computed on
             log(1 + purchases) with weekly period. For learning, features use
             data up to the end of the training window, where each model's
             validation loss was measured; for forecasting, they use data up to
             the end of the validation window, the decision date.
  target     validation MAPE of each base model in the cell (the criterion of every
             other selection and weighting rule in the paper), divided by the
             cell's mean over the five models so cells are comparable.
  FFORMA     gradient-boosted trees (XGBoost) with the FFORMA objective: the
             softmax of the five outputs are combination weights, and training
             minimises the weighted validation loss. The forecast is the weighted
             combination of the five base forecasts.
  FFORMS     a gradient-boosted classifier predicting which model has the lowest
             validation loss; the forecast is that model's.

Two training pools, mirroring the portfolio rules of Section 4.3:

  full panel     cross-fitted by organisation: each organisation's cells are
                 predicted by a model trained on all other organisations' cells.
                 Like full-panel selection, this uses validation windows that end
                 after some cells' decision dates.
  accumulating   each cell is predicted by a model trained only on cells whose
                 validation windows ended on or before its decision date (the pool
                 of Table 4, so pool sizes match it).

Settings are fixed in advance and not tuned on test results: 150 rounds, depth 4,
learning rate 0.05, row subsample 0.9, column subsample 0.8, seed 0, one thread.
A sensitivity grid over rounds and depth is reported. A further check replaces
validation MAPE with validation-window RelMAE on origins 1 and 2, whose
validation windows coincide with the previous origin's test window.

Forecasts are clipped at zero before scoring, as everywhere else (Section 4.2).

Outputs: results/fforma_percell.csv, results/fforma_summary.csv, and a console
report. Features are cached in code/.cache/fforma_features.csv.
"""

import sys, os as _os
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import CORPUS, FORECASTS, RESULTS, VALIDATION_SUMMARY, CACHE

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
import xgboost as xgb

BASE = ["sarimax", "bayesianpymc", "prophet", "neuralprophet", "catboost"]
REFS = ["ens_trimmed", "catboost", "sel_val"]
XGB = dict(max_depth=4, eta=0.05, subsample=0.9, colsample_bytree=0.8, min_child_weight=1,
           seed=0, nthread=1)
ROUNDS = 150
FEATURE_CACHE = CACHE / "fforma_features.csv"


# ---------------------------------------------------------------- inputs -----------
def load_inputs():
    pc = pd.read_csv(RESULTS / "percell_test_metrics.csv").pivot_table(
        index=["series", "origin"], columns="method", values="skill")
    cells = pc.index                                            # the 293 evaluated cells
    vs = pd.read_csv(VALIDATION_SUMMARY)
    val = (vs[vs.model.isin(BASE)].pivot_table(index=["series", "origin"], columns="model",
                                               values="val_mape")[BASE].loc[cells])
    bounds = pd.read_csv(RESULTS / "cell_split_boundaries.csv").set_index(["series", "origin"])
    corp = pd.read_csv(CORPUS)
    corp["s10"] = corp.SERIES_ID.str[:10]
    org = corp.drop_duplicates("s10").set_index("s10").ORGANISATION_ID
    return pc, cells, val, bounds, corp, org


def features(cells, bounds, corp):
    if FEATURE_CACHE.exists():
        F = pd.read_csv(FEATURE_CACHE)
    else:
        from tsfeatures import tsfeatures
        parts = []
        for s, k in cells:
            d = corp[corp.s10 == s].sort_values("DATE_DAY")
            r = bounds.loc[(s, k)]
            for tag, end in (("train", r.train_end), ("trainval", r.validation_end)):
                x = d[d.DATE_DAY <= end]
                parts.append(pd.DataFrame({"unique_id": f"{s}|{k}|{tag}",
                                           "ds": pd.to_datetime(x.DATE_DAY),
                                           "y": np.log1p(x.ALL_PURCHASES.to_numpy(float))}))
        F = tsfeatures(pd.concat(parts, ignore_index=True), freq=7, threads=1)
        F.to_csv(FEATURE_CACHE, index=False)
    F[["series", "origin", "tag"]] = F.unique_id.str.split("|", expand=True)
    F["origin"] = F.origin.astype(int)
    F = F.drop(columns=["unique_id", "nperiods", "seasonal_period"]).replace([np.inf, -np.inf], np.nan)
    F = F.sort_values(["series", "origin", "tag"])
    Xtr = F[F.tag == "train"].set_index(["series", "origin"]).drop(columns="tag").loc[cells]
    Xte = F[F.tag == "trainval"].set_index(["series", "origin"]).drop(columns="tag").loc[cells]
    return Xtr.to_numpy(float), Xte.to_numpy(float), list(Xtr.columns)


def test_windows(cells):
    """Actuals, seasonal-naive and clipped base forecasts for each cell's test window."""
    out = {}
    for s, k in cells:
        d = pd.read_csv(FORECASTS / f"{s}_origin{k}.csv")
        P = np.clip(np.column_stack([d[f"{m}__yhat"].to_numpy(float) for m in BASE]), 0.0, None)
        out[(s, k)] = (d.actual.to_numpy(float), d.naive.to_numpy(float), P)
    return out


def relmae(Y, key, w):
    y, nv, P = Y[key]
    return float(np.mean(np.abs(y - P @ w)) / np.mean(np.abs(y - nv)))


# ---------------------------------------------------------------- learners ---------
def softmax(z):
    z = z - z.max(axis=1, keepdims=True); e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fforma_objective(L):
    """Gradient and (positive) Hessian approximation of sum_m softmax(p)_m L_m."""
    def obj(pred, dtrain):
        w = softmax(pred.reshape(len(L), len(BASE)))
        Lbar = (w * L).sum(axis=1, keepdims=True)
        g = w * (L - Lbar)
        h = np.maximum(w * (1 - w) * np.abs(L - Lbar), 1e-6)
        return g.reshape(-1), h.reshape(-1)
    return obj


def fforma(Xtr, Ltr, Xte, rounds=ROUNDS, depth=XGB["max_depth"]):
    params = {**XGB, "max_depth": depth, "num_class": len(BASE), "disable_default_eval_metric": 1}
    bst = xgb.train(params, xgb.DMatrix(Xtr, label=np.zeros(len(Xtr))), num_boost_round=rounds,
                    obj=fforma_objective(Ltr))
    raw = bst.predict(xgb.DMatrix(Xte), output_margin=True).reshape(len(Xte), len(BASE))
    return softmax(raw)


def fforms(Xtr, Ltr, Xte):
    best = Ltr.argmin(axis=1)
    present = np.unique(best)
    if len(present) == 1:                                  # one class in the pool: choose it
        return np.eye(len(BASE))[np.full(len(Xte), present[0])]
    clf = xgb.XGBClassifier(n_estimators=ROUNDS, max_depth=XGB["max_depth"], learning_rate=XGB["eta"],
                            subsample=XGB["subsample"], colsample_bytree=XGB["colsample_bytree"],
                            min_child_weight=XGB["min_child_weight"], random_state=0, n_jobs=1)
    clf.fit(Xtr, np.searchsorted(present, best))
    pick = present[clf.predict_proba(Xte).argmax(axis=1)]
    return np.eye(len(BASE))[pick]


# ---------------------------------------------------------------- reporting --------
def describe(v):
    v = np.asarray(v, float)
    return dict(mean=v.mean(), geomean=float(np.exp(np.log(np.clip(v, 1e-9, None)).mean())),
                median=float(np.median(v)), p90=float(np.quantile(v, .9)), max=v.max(),
                beats_naive=float((v < 1).mean()))


def paired(a, b, ser, org):
    """Wins and Wilcoxon p for a - b at cell, series and organisation level (negative = a better)."""
    d = pd.Series(np.asarray(a) - np.asarray(b))
    d = d.where(d.abs() > 1e-9, 0.0)    # identical forecasts (e.g. FFORMS choosing CatBoost) are ties
    out = {}
    for lab, g in (("cells", None), ("series", ser), ("orgs", org)):
        v = d.to_numpy() if g is None else d.groupby(np.asarray(g)).mean().to_numpy()
        out[f"{lab}_wins"] = f"{int((v < 0).sum())}/{len(v)}"
        out[f"{lab}_p"] = float(stats.wilcoxon(v).pvalue)
    out["mean_diff"] = float(d.mean())
    return out


def main():
    pc, cells, val, bounds, corp, org = load_inputs()
    Xtr, Xte, fnames = features(cells, bounds, corp)
    Y = test_windows(cells)
    keys = list(cells)
    V = val.to_numpy(float)
    L = V / V.mean(axis=1, keepdims=True)
    orgs = np.array([org[s] for s, _ in keys])
    sers = np.array([s for s, _ in keys])
    print(f"cells {len(keys)}, series {len(set(sers))}, organisations {len(set(orgs))}, features {len(fnames)}")
    check = max(abs(relmae(Y, c, np.eye(5)[i]) - pc.loc[c, m]) for c in keys for i, m in enumerate(BASE))
    print(f"check: recomputed base-model RelMAE vs deposited, max |diff| = {check:.1e}")

    # full panel: cross-fitted by organisation
    W_a = np.zeros((len(keys), 5)); W_s = np.zeros((len(keys), 5))
    for o in np.unique(orgs):
        te = np.where(orgs == o)[0]; tr = np.where(orgs != o)[0]
        W_a[te] = fforma(Xtr[tr], L[tr], Xte[te]); W_s[te] = fforms(Xtr[tr], L[tr], Xte[te])

    # accumulating: pool of cells whose validation windows ended by the decision date
    vend = pd.to_datetime(bounds.loc[keys].validation_end).to_numpy()
    pool = np.array([int((vend <= vend[i]).sum()) for i in range(len(keys))])
    A_a = np.zeros((len(keys), 5)); A_s = np.zeros((len(keys), 5))
    for i in range(len(keys)):
        tr = np.where(vend <= vend[i])[0]
        A_a[i] = fforma(Xtr[tr], L[tr], Xte[[i]])[0]; A_s[i] = fforms(Xtr[tr], L[tr], Xte[[i]])[0]

    res = pc.loc[keys, REFS].copy()
    for name, W in (("fforma", W_a), ("fforms", W_s), ("fforma_acc", A_a), ("fforms_acc", A_s)):
        res[name] = [relmae(Y, k, W[j]) for j, k in enumerate(keys)]
    res["pool"] = pool
    for i, m in enumerate(BASE):
        res[f"w_{m}"] = W_a[:, i]
    res["fforms_pick"] = [BASE[j] for j in W_s.argmax(axis=1)]
    res.to_csv(RESULTS / "fforma_percell.csv")

    # summary and paired tests
    rows = []
    for m in ["ens_trimmed", "catboost", "fforma", "fforma_acc", "fforms", "fforms_acc", "sel_val"]:
        r = {"method": m, **describe(res[m])}
        for ref in REFS:
            if ref != m:
                t = paired(res[m], res[ref], sers, orgs)
                r.update({f"vs_{ref}_{k}": v for k, v in t.items()})
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(RESULTS / "fforma_summary.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n=== FEATURE-BASED BENCHMARKS, 293 cells (RelMAE, lower is better) ===")
    print(S[["method", "mean", "geomean", "median", "p90", "max", "beats_naive"]].round(3).to_string(index=False))
    print("\n=== PAIRED COMPARISONS (difference = method minus reference; wins = cells/series/orgs where the method is better) ===")
    for m in ["fforma", "fforma_acc", "fforms", "fforms_acc"]:
        r = S.set_index("method").loc[m]
        for ref in REFS:
            print(f"  {m:10s} vs {ref:11s}: diff {r[f'vs_{ref}_mean_diff']:+.4f} | cells {r[f'vs_{ref}_cells_wins']:>7s} p={r[f'vs_{ref}_cells_p']:.2g}"
                  f" | series {r[f'vs_{ref}_series_wins']:>5s} p={r[f'vs_{ref}_series_p']:.2g} | orgs {r[f'vs_{ref}_orgs_wins']:>5s} p={r[f'vs_{ref}_orgs_p']:.2g}")

    print("\n=== FULL-PANEL FFORMA WEIGHTS (mean over cells) and FFORMS PICKS ===")
    print("  weights:", {m: round(float(W_a[:, i].mean()), 3) for i, m in enumerate(BASE)})
    print("  cells with one weight above 0.9:", f"{(W_a.max(axis=1) > 0.9).mean():.1%}")
    print("  FFORMS picks:", res.fforms_pick.value_counts().to_dict())

    print("\n=== ACCUMULATING POOL, by pool size (as Table 4) ===")
    grp = pd.cut(res.pool, [0, 49, 149, 10**6], labels=["fewer than 50", "50 to 149", "150 or more"])
    G = res.groupby(grp, observed=True)[["fforma_acc", "fforms_acc", "ens_trimmed"]].mean()
    G.insert(0, "cells", res.groupby(grp, observed=True).size())
    print(G.round(3).to_string())

    print("\n=== SENSITIVITY: full-panel FFORMA mean RelMAE by rounds and depth ===")
    for rounds in (50, 150, 400):
        line = []
        for depth in (2, 4, 6):
            W = np.zeros((len(keys), 5))
            for o in np.unique(orgs):
                te = np.where(orgs == o)[0]; tr = np.where(orgs != o)[0]
                W[te] = fforma(Xtr[tr], L[tr], Xte[te], rounds=rounds, depth=depth)
            line.append(f"depth {depth}: {np.mean([relmae(Y, k, W[j]) for j, k in enumerate(keys)]):.3f}")
        print(f"  rounds {rounds:3d}  " + "   ".join(line))

    print("\n=== LOSS CHECK: validation-window RelMAE instead of validation MAPE (origins 1-2) ===")
    idx = {c: i for i, c in enumerate(keys)}
    sub = [c for c in keys if c[1] > 0 and (c[0], c[1] - 1) in idx]
    rows_ = np.array([idx[c] for c in sub])
    LM = np.array([[relmae(Y, (s, k - 1), np.eye(5)[i]) for i in range(5)] for s, k in sub])
    LM = LM / LM.mean(axis=1, keepdims=True)
    o2 = orgs[rows_]; out = {}
    for name, Lx in (("validation MAPE", L[rows_]), ("validation RelMAE", LM)):
        W = np.zeros((len(sub), 5))
        for o in np.unique(o2):
            te = np.where(o2 == o)[0]; tr = np.where(o2 != o)[0]
            W[te] = fforma(Xtr[rows_[tr]], Lx[tr], Xte[rows_[te]])
        out[name] = np.array([relmae(Y, k, W[j]) for j, k in enumerate(sub)])
    d = out["validation RelMAE"] - out["validation MAPE"]
    print(f"  {len(sub)} cells: FFORMA on validation MAPE {out['validation MAPE'].mean():.3f}, "
          f"on validation RelMAE {out['validation RelMAE'].mean():.3f} "
          f"(difference {d.mean():+.4f}, Wilcoxon p={stats.wilcoxon(d).pvalue:.2g}); "
          f"trimmed mean on the same cells {res.loc[sub, 'ens_trimmed'].mean():.3f}")


if __name__ == "__main__":
    main()
