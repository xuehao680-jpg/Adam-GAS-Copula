"""Chapter 6. Replay the fitted specifications or refit them on pre-year data."""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from . import kernel as K
from .innovation_kernel import innovation_filter
from .shock_kernel import shock_filter
from .common import check_stop, panel, CONFIG
from .risk_functions import ExtendedInnovation, extended_innovation_quantile_es, fz0_loss

MODELS = (
    "garch",
    "gjr_garch",
    "egarch",
    "current_score_gas",
    "symmetric_gas_adam",
    "leverage_gas_adam",
)
ADAMS = MODELS[-2:]
PROFILES = {
    key: dict(omega=[-a, a], gamma=[0.0, g], beta=[0.0, b], delta=[0.0, g])
    for key, a, g, b in [
        ("original", 10.0, 5.0, 0.999),
        ("expanded", 20.0, 10.0, 0.9999),
        ("wide", 40.0, 20.0, 0.999999),
    ]
}


def constants(c):
    return K.distribution_constants(c["distribution"], c["shape"])


def path_nll(model, c, p, y, con):
    check_stop()
    dc, sh, lam, ea = con
    if model not in ADAMS:
        return K.conventional_filter_nll(y, p, MODELS.index(model), dc, sh, lam, ea)
    b1, b2, cap = c["beta1"], c["beta2"], c["clip_grad"]
    if model == ADAMS[1] and c["relax"]:
        return shock_filter(y, p, b1, b2, cap, dc, sh, lam)
    if model == ADAMS[0] and c["kappa"] > 0.0:
        return innovation_filter(y, p, b1, b2, cap, dc, sh, lam, c["kappa"])[:2]
    f, ll, *_ = K.enhanced_filter(
        y,
        p[0],
        p[1],
        p[2],
        p[3] if model == ADAMS[1] else 0.0,
        0.0,
        0.0,
        2.0,
        b1,
        b2,
        1e-8,
        cap,
        dc,
        sh,
        lam,
        0,
        model == ADAMS[1],
        True,
    )
    return f, -ll


def predict(frame, c, refit=False):
    from .fit_functions import fit
    from .inference import losses

    year, model = int(c["year"]), c["model"]
    first = max(pd.Timestamp("2018-05-17"), pd.Timestamp(year, 1, 1))
    train = frame[frame.date < first]
    if c["window"]:
        if len(train) < int(c["window"]):
            raise ValueError("Insufficient training history")
        train = train.tail(int(c["window"]))
    test = frame[(frame.date >= first) & (frame.date.dt.year == year)].copy()
    if test.empty or train.empty:
        raise ValueError(f"Missing observations for {c['market']} in {year}")
    p = fit(model, c, train.returns.to_numpy())["params"] if refit else json.loads(c["params"])
    y = np.r_[train.returns, test.returns]
    f, _ = path_nll(model, c, np.array(p, dtype=float), y, constants(c))
    h = np.exp(f[len(train) :])
    test["forecast_variance"] = h
    r = test.returns.to_numpy()
    for k, a in losses(r, h).items():
        test[k] = a
    law = ExtendedInnovation(c["distribution"], c["shape"])
    for alpha, tag in [(0.01, "01"), (0.05, "05")]:
        q, e = (
            np.sqrt(h)[None, :] * np.asarray(extended_innovation_quantile_es(law, alpha))[:, None]
        )
        test["VaR_" + tag] = q
        test["ES_" + tag] = e
        test["FZ0_" + tag] = fz0_loss(r, q, e, alpha)
    return test, p


def select_kappa(train, c):
    """Choose the symmetric second moment on four 252-day pre-forecast folds."""
    from .fit_functions import fit, FitRejected

    scores = {}
    for k in (0.0, 0.25, 0.5):
        cfg = dict(c, kappa=k)
        vals = []
        for fold in range(4):
            end = len(train) - (3 - fold) * 252
            start = end - 252
            if start < max(21, int(c["window"])):
                raise ValueError("Incomplete validation history")
            y = train[max(0, start - int(c["window"])) if c["window"] else 0 : end]
            try:
                params = fit(ADAMS[0], cfg, y[:-252])["params"]
            except FitRejected:
                break
            f, _ = path_nll(ADAMS[0], cfg, np.asarray(params), y, constants(cfg))
            vals.append(float(np.mean(f[-252:] + y[-252:] ** 2 / np.exp(f[-252:]))))
        if len(vals) == 4:
            scores[k] = float(np.mean(vals))
    if not scores:
        raise ValueError("All kappa candidates rejected")
    return min(scores, key=scores.get)


def main():
    from .inference import paired_results, hac_dm_one_sided, calibration_tests, adjustment

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/annual"))
    ap.add_argument("--markets", nargs="+")
    ap.add_argument("--years", nargs="+", type=int)
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--select-kappa", action="store_true")
    ap.add_argument("--bootstrap", action="store_true")
    args = ap.parse_args()
    conf = pd.read_csv(CONFIG / "annual.csv", float_precision="round_trip")
    if args.select_kappa and not args.refit:
        ap.error("--select-kappa requires --refit")
    if args.bootstrap and (args.markets or args.years):
        ap.error("Paired tests require all markets and years")
    for col, chosen in [("market", args.markets), ("year", args.years)]:
        if chosen:
            if set(chosen) - set(conf[col]):
                ap.error(f"Unknown {col}")
            conf = conf[conf[col].isin(chosen)]
    args.out.mkdir(parents=True, exist_ok=False)
    paths, summary, tail, params = {}, [], [], []
    for market, g in conf.groupby("market"):
        data = panel(args.data, market)
        for model, sub in g.groupby("model"):
            frames = []
            for c in sub.sort_values("year").to_dict("records"):
                if args.select_kappa and model == ADAMS[0]:
                    first = max(pd.Timestamp("2018-05-17"), pd.Timestamp(c["year"], 1, 1))
                    c["kappa"] = select_kappa(data[data.date < first].returns.to_numpy(), c)
                f, p = predict(data, c, args.refit)
                params.append(
                    dict(
                        market=market,
                        model=model,
                        year=c["year"],
                        params=json.dumps(p),
                        kappa=c["kappa"],
                    )
                )
                frames.append(f)
            f = pd.concat(frames, ignore_index=True)
            paths[market, model, "QLIKE"] = f
            f.to_csv(args.out / f"{market}__{model}.csv.gz", index=False)
            summary.append(
                dict(
                    market=market,
                    model=model,
                    **f[["QLIKE", "MAE", "MSE", "FZ0_01", "FZ0_05"]].mean().to_dict(),
                )
            )
            for tag, alpha in [("01", 0.01), ("05", 0.05)]:
                q = f["VaR_" + tag].to_numpy()
                hits = (f.returns.to_numpy() <= q).astype(int)
                tail.append(
                    dict(
                        market=market, model=model, alpha=alpha, **calibration_tests(hits, q, alpha)
                    )
                )
    table = pd.DataFrame(summary)
    table.to_csv(args.out / "market_scores.csv", index=False)
    equal = table.groupby("model").mean(numeric_only=True)
    equal.to_csv(args.out / "summary.csv")
    print(equal.round(6))
    pd.DataFrame(params).to_csv(args.out / "fitted.csv", index=False)
    t = pd.DataFrame(tail)
    for _, ix in t.groupby("alpha").groups.items():
        for test in ("Coverage", "Independence", "DQ", "Conditional_Coverage"):
            t.loc[ix, test + "_BH"] = adjustment(t.loc[ix, test + "_Pvalue"], "BH")
    t.to_csv(args.out / "tail_tests.csv", index=False)
    if args.bootstrap:
        local, overall = paired_results(
            sorted(conf.market.unique()),
            paths,
            {"hac_dm_one_sided": hac_dm_one_sided},
            5000,
            20261012,
        )
        local.to_csv(args.out / "paired_market.csv", index=False)
        overall.to_csv(args.out / "paired_global.csv", index=False)


if __name__ == "__main__":
    main()
