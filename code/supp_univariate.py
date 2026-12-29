"""Univariate benchmarks without the spend covariates: AutoTheta, AutoARIMA and AutoETS
(statsforecast), each with weekly seasonality, fitted on training and validation data
and forecasting the test window, like the refitted base models. AutoETS is restricted to
damped trends: unrestricted, it chose undamped additive trends in its worst cells, which
extrapolated over test windows of up to 210 days give errors up to 17 times the benchmark's.

Slow (AutoARIMA takes about half an hour on four cores). Results are cached per cell in
code/.cache/univariate/, so an interrupted run resumes. Output:
results/univariate_benchmarks.csv (per-cell RelMAE) and a console summary.

Usage: python code/supp_univariate.py [--workers 4]
"""
import sys, os as _os, argparse, warnings
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import CORPUS, FORECASTS, RESULTS, CACHE
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import get_context

MODELS = ["autotheta", "autoarima", "autoets"]
TAG = {"autotheta": "autotheta", "autoarima": "autoarima", "autoets": "autoets-damped"}  # cache file prefix
OUT = CACHE / "univariate"


def fit_one(args):
    model, s, k, train, y, nv = args
    f = OUT / f"{TAG[model]}_{s}_{k}.txt"
    if f.exists():
        return
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS, AutoARIMA, AutoTheta
    m = {"autotheta": AutoTheta(season_length=7), "autoarima": AutoARIMA(season_length=7),
         "autoets": AutoETS(season_length=7, damped=True)}[model]
    df = pd.DataFrame({"unique_id": "x", "ds": pd.to_datetime(train[0]), "y": train[1]})
    fc = StatsForecast(models=[m], freq="D", n_jobs=1).forecast(df=df, h=len(y))
    yhat = np.clip(fc.iloc[:, -1].to_numpy(float), 0, None)
    rel = np.mean(np.abs(y - yhat)) / np.mean(np.abs(y - nv))
    f.write_text(repr(float(rel)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pc = pd.read_csv(RESULTS / "percell_test_metrics.csv")[["series", "origin"]].drop_duplicates()
    cells = list(map(tuple, pc.sort_values(["series", "origin"]).values))
    bnd = pd.read_csv(RESULTS / "cell_split_boundaries.csv").set_index(["series", "origin"])
    corp = pd.read_csv(CORPUS); corp["s10"] = corp.SERIES_ID.str[:10]
    jobs = []
    for s, k in cells:
        d = corp[corp.s10 == s].sort_values("DATE_DAY"); d = d[d.DATE_DAY <= bnd.loc[(s, k), "validation_end"]]
        fc = pd.read_csv(FORECASTS / f"{s}_origin{k}.csv")
        for model in MODELS:
            jobs.append((model, s, k, (d.DATE_DAY.values, d.ALL_PURCHASES.to_numpy(float)),
                         fc.actual.to_numpy(float), fc.naive.to_numpy(float)))
    with get_context("spawn").Pool(a.workers) as p:
        for _ in p.imap_unordered(fit_one, jobs):
            pass
    rows = [dict(series=s, origin=k, **{m: float((OUT / f"{TAG[m]}_{s}_{k}.txt").read_text()) for m in MODELS})
            for s, k in cells]
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "univariate_benchmarks.csv", index=False)
    for m in MODELS:
        v = R[m]
        print(f"{m:10s} mean {v.mean():.3f}  geo {np.exp(np.log(v.clip(1e-9)).mean()):.3f}  "
              f"median {v.median():.3f}  beats naive {(v < 1).mean():.0%}  max {v.max():.2f}")


if __name__ == "__main__":
    main()
