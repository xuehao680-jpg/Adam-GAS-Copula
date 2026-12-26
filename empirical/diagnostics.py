"""Pre-evaluation sample statistics and event-window forecast comparisons."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller
from .annual import MODELS
from .common import panel, CONFIG

EVENTS = {
    "2022-02-24": ["S&P_500", "DAX_30"],
    "2023-03-10": ["S&P_500", "FTSE_100", "DAX_30"],
    "2024-08-05": ["S&P_500", "DAX_30"],
}


def describe(data, market):
    frame = panel(data, market)
    r = frame.loc[frame.date < "2018-05-17", "returns"].to_numpy()
    e = r - r.mean()
    sd = np.std(r, ddof=1)
    adf = adfuller(r, maxlag=20, regression="c", autolag="AIC")
    row = dict(
        market=market,
        n=len(r),
        mean=r.mean(),
        sd=sd,
        se_mean=sd / np.sqrt(len(r)),
        minimum=r.min(),
        maximum=r.max(),
        skewness=skew(r, bias=False),
        kurtosis=kurtosis(r, bias=False, fisher=False),
        adf=adf[0],
        adf_p=adf[1],
        adf_lag=adf[2],
    )
    lags = [5, 10, 20]
    for x, name in [(r, "return"), (e**2, "square")]:
        lb = acorr_ljungbox(x, lags=lags, return_df=True)
        for lag in lags:
            row[f"{name}_lb_{lag}"], row[f"{name}_lb_p_{lag}"] = lb.loc[
                lag, ["lb_stat", "lb_pvalue"]
            ]
    for lag in lags:
        row[f"arch_lm_{lag}"], row[f"arch_p_{lag}"] = het_arch(e, nlags=lag, ddof=1)[:2]
    return row


def events(folder):
    for date, markets in EVENTS.items():
        ref = pd.Timestamp(date)
        for market in markets:
            for model in MODELS:
                f = pd.read_csv(folder / f"{market}__{model}.csv.gz", parse_dates=["date"])
                d = f.loc[f.date.between(ref - pd.Timedelta(days=30), ref + pd.Timedelta(days=60))]
                if d.empty:
                    raise ValueError(f"No observations in {market} window {date}")
                yield dict(
                    event=date,
                    market=market,
                    model=model,
                    n=len(d),
                    QLIKE=d.QLIKE.mean(),
                    MAE=d.MAE.mean(),
                    MSE=d.MSE.mean(),
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--annual", type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs/diagnostics"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    markets = pd.read_csv(CONFIG / "annual.csv").market.unique()
    pd.DataFrame([describe(args.data, m) for m in markets]).to_csv(
        args.out / "descriptive.csv", index=False
    )
    if args.annual:
        pd.DataFrame(events(args.annual)).to_csv(args.out / "events.csv", index=False)
