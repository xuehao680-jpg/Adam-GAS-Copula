"""Replay local dependence, conditional risk and USD portfolios from frozen parameters."""

from functools import lru_cache
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import copula_extension as cp
from .common import check_stop, panel, CONFIG
from .covar import covar_for_path
from .marginal_path import forecast
from .historical_portfolio import holdings
from .cached_portfolio_scenarios import ScenarioCache
from .portfolio_core import log_portfolio_return, empirical_risk
from .portfolio_daily import fz0

SEEDS = (20260808, 20260809, 20260810)
FX = {
    "CAC_40": ("DEXUSEU", 1),
    "DAX_30": ("DEXUSEU", 1),
    "FTSE_100": ("DEXUSUK", 1),
    "Hang_Seng": ("DEXHKUS", -1),
    "IBOVESPA": ("DEXBZUS", -1),
    "DJIA": (None, 0),
    "NASDAQ_Composite": (None, 0),
}


def marginal(y, c):
    return forecast(
        y,
        dict(Model=c.model, Distribution=c.distribution, Shape=c.shape),
        json.loads(c.parameters),
        json.loads(c.mean),
    )


def family_spec(key):
    return ("student_t", int(key.split("_")[-1])) if key.startswith("student_t_df_") else (key, 8)


def local_margin(folder, c):
    data = panel(folder, c.market)
    data = data[data.date.dt.year <= c.year]
    return marginal(data.returns, c).assign(date=data.date)


def usd_intervals(folder, fx, partner):
    """Restrict both accumulated return series to observed common USD dates."""

    def levels(m):
        data = panel(folder, m)
        first = pd.Timestamp("2002-03-01")
        if data.date.iloc[0] != pd.Timestamp("2002-03-04"):
            raise ValueError("USD runs require the full return history from 2002-03-04")
        return pd.Series(
            np.r_[0.0, data.returns.cumsum()], index=pd.DatetimeIndex([first, *data.date])
        )

    ca, cb = levels("S&P_500"), levels(partner)
    dates = ca.index.intersection(cb.index)
    series, sign = FX[partner]
    if series:
        rates = pd.read_csv(fx / f"{series}.csv")
        values = pd.to_numeric(rates[series], errors="coerce")
        quotes = pd.Series(values.to_numpy(), index=pd.to_datetime(rates.iloc[:, 0])).dropna()
        if not quotes.index.is_unique or (quotes <= 0).any():
            raise ValueError("Invalid FX series")
        dates = dates.intersection(quotes.index).sort_values()
        conversion = 100 * np.log(np.power(quotes.loc[dates].to_numpy(float), sign))
    else:
        conversion = 0.0
    a = np.diff(ca.loc[dates].to_numpy())
    b = np.diff(cb.loc[dates].to_numpy() + conversion)
    return pd.DataFrame(
        dict(
            start_date=dates[:-1].strftime("%Y-%m-%d"),
            end_date=dates[1:].strftime("%Y-%m-%d"),
            r1=a,
            r2=b,
        )
    )


def usd_inputs(d, partner):
    if d.empty or d.start_date.duplicated().any() or d.end_date.duplicated().any():
        raise ValueError("Incomplete USD history")
    d = d.assign(
        pair_id="S&P_500__" + partner,
        interval_id=d.start_date + "__" + d.end_date,
        currency="USD",
        return_unit="percent_log_return",
        forecast_target="common_interval_usd_index_return",
    )
    first = int(np.flatnonzero(d.end_date.ge("2018-01-01"))[0])
    ledger = holdings(
        d, evaluation_start=first, rule="equal", cost_bps=0, valuation_mode="historical_date_index"
    )
    return d.merge(
        ledger[["end_date", "weight", "net_log_return"]],
        how="left",
        on="end_date",
        validate="one_to_one",
    )


def risk_rows(d, params, fam, df, dep, n):
    """One path, equal weights at month openings, three randomized Halton samples."""
    for seed in SEEDS:
        cache = ScenarioCache(n, seed)
        scores = {a: [] for a in (0.01, 0.05)}
        for r, rho in zip(d.itertuples(), dep, strict=True):
            check_stop()
            z = cache.standardized(fam, rho, df, params)
            draws = log_portfolio_return(
                [r.conditional_mean_a, r.conditional_mean_b]
                + z * np.sqrt([r.forecast_variance_a, r.forecast_variance_b]),
                r.weight,
            )
            for alpha, v in scores.items():
                q, e = empirical_risk(draws, alpha)
                v.append(fz0(r.net_log_return, q, e, alpha))
        for alpha, v in scores.items():
            yield dict(alpha=alpha, n=n, seed=seed, FZ0=float(np.mean(v)), observations=len(v))


def run(a):
    mode = a.mode
    params = pd.read_csv(CONFIG / f"{mode}_copulas.csv", float_precision="round_trip")
    if mode == "local":
        params = params.loc[params.status.eq("SCORED")]
    for k, v in [("partner", a.partner), ("year", a.year), ("family", a.family)]:
        if v is not None:
            params = params[params[k].eq(v)]
    params = params[params.groupby(["partner", "year", "family"]).model.transform("nunique") == 3]
    if params.empty:
        raise ValueError("No matching common configurations")
    a.out.mkdir(parents=True, exist_ok=False)
    margins = pd.read_csv(CONFIG / f"{mode}_margins.csv", float_precision="round_trip")
    settings = {(r.market, r.year, r.side): r for r in margins.itertuples()}

    @lru_cache(maxsize=20)
    def local(m, y):
        return local_margin(a.data, settings[m, y, "local"])

    @lru_cache(maxsize=2)
    def usd(p):
        return usd_inputs(usd_intervals(a.data, a.fx, p), p)

    rows = []
    fitted = []
    for (partner, year), block in params.groupby(["partner", "year"]):
        if mode == "local":
            d = local("S&P_500", year).merge(
                local(partner, year), on="date", suffixes=("_a", "_b"), validate="one_to_one"
            )
            sb = settings[partner, year, "local"]
        else:
            original = usd(partner)
            dates = pd.to_datetime(original.end_date)
            d = original.loc[dates.dt.year <= year].copy().reset_index(drop=True)
            d["date"] = pd.to_datetime(d.end_date)
            sa, sb = (settings[partner, year, s] for s in ("a", "b"))
            d = pd.concat(
                [d, marginal(d.r1, sa).add_suffix("_a"), marginal(d.r2, sb).add_suffix("_b")],
                axis=1,
            )
        d["role"] = np.select(
            [d.date.dt.year <= year - 4, d.date.dt.year < year],
            ["calibration", "validation"],
            default="test",
        )
        if d.role.nunique() != 3:
            raise ValueError("Three nonempty date segments required")
        test = d.role.eq("test").to_numpy()
        val = d.role.eq("validation").to_numpy()
        z = d[["standardized_residual_a", "standardized_residual_b"]].to_numpy()
        for key, g in block.groupby("family"):
            if set(g.model) != set(cp.MODELS):
                continue
            fam, df = family_spec(key)
            prepared = cp.prepare(d[["pit_a", "pit_b"]].to_numpy(), fam, df)
            for c in g.itertuples():
                check_stop()
                theta = json.loads(c.parameters)
                if a.refit:
                    from .refit import refit

                    fit = refit(d.loc[d.role == "calibration"], partner, year, key, c.model)
                    fitted.append(fit)
                    pd.DataFrame(fitted).to_csv(a.out / "refits.csv", index=False)
                    if not fit["valid"]:
                        raise RuntimeError(f"Refit rejected. Check {a.out/'refits.csv'}")
                    theta = fit["parameters"]
                path = cp.replay(prepared, c.model, theta, z)
                identity = dict(partner=partner, year=year, family=key, model=c.model)
                if mode == "local":
                    frame = d.rename(
                        columns={"conditional_mean_b": "mu_b", "forecast_variance_b": "h_b"}
                    ).assign(dependence_before_return=path.dependence_parameters)
                    meta = dict(
                        margin_identities=dict(b=dict(distribution=sb.distribution, shape=sb.shape))
                    )
                    _, conditional = covar_for_path(dict(family_key=fam, df=df), frame, meta)
                    rows.append(
                        dict(
                            **identity,
                            validation=-path.log_densities[val].mean(),
                            test=-path.log_densities[test].mean(),
                            covar_01=conditional[0]["mean_standardized_delta"],
                            covar_05=conditional[1]["mean_standardized_delta"],
                        )
                    )
                else:
                    laws = [(s.distribution, s.shape) for s in (sa, sb)]
                    for row in risk_rows(
                        d[test], laws, fam, df, path.dependence_parameters[test], a.draws
                    ):
                        rows.append(dict(**identity, **row))
        print(partner, year, len(rows), flush=True)
        if rows:
            pd.DataFrame(rows).to_csv(a.out / "cells.csv", index=False)
    if not rows:
        raise ValueError("No shared model configurations")
    f = pd.DataFrame(rows)
    if mode == "local":
        metrics = ["validation", "test", "covar_01", "covar_05"]
        equal = f.groupby("model")[metrics].mean()
        f["family_class"] = f.family.map(lambda s: family_spec(s)[0])
        regions = {
            "CAC_40": "Europe",
            "DAX_30": "Europe",
            "FTSE_100": "Europe",
            "DJIA": "United_States",
            "NASDAQ_Composite": "United_States",
            "Hang_Seng": "Asia",
            "Nikkei_225": "Asia",
            "SSE_Composite": "Asia",
            "South_Africa_Top_40": "South_Africa",
            "IBOVESPA": "Brazil",
        }
        f["region"] = f.partner.map(regions)
        wide = f.pivot(
            index=["region", "partner", "year", "family"], columns="model", values="test"
        )
        differences = wide.subtract(wide.gas, axis=0).drop(columns="gas")
        for k in ("region", "partner", "family"):
            differences.groupby(level=k).agg(["size", "mean"]).to_csv(
                a.out / f"test_differences_by_{k}.csv"
            )
        for k in ("partner", "family", "family_class"):
            grp = f.groupby([k, "model"])[metrics].mean()
            grp.to_csv(a.out / f"by_{k}.csv")
            grp.groupby("model").mean().to_csv(a.out / f"equal_{k}.csv")
            if f[k].nunique() > 1:
                pd.concat(
                    {
                        v: f[f[k] != v].groupby("model")[metrics].mean()
                        for v in sorted(f[k].unique())
                    },
                    names=["excluded"],
                ).to_csv(a.out / f"leave_one_{k}.csv")
    else:
        group = f.groupby(["partner", "year", "family", "model", "alpha"]).FZ0.mean()
        group.to_csv(a.out / "by_configuration.csv")
        equal = group.groupby(["alpha", "model"]).mean().unstack()
    equal.to_csv(a.out / "summary.csv")
    print(equal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["local", "usd"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--fx", type=Path, default=Path("data/fx"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--partner")
    p.add_argument("--year", type=int)
    p.add_argument("--family")
    p.add_argument("--draws", type=int, choices=[4096, 16384, 65536], default=65536)
    p.add_argument(
        "--refit",
        action="store_true",
        help="Re-estimate one selected set of three Copulas, holding margins fixed",
    )
    args = p.parse_args()
    if args.refit and not all((args.partner, args.year, args.family)):
        p.error("--refit requires --partner, --year and --family")
    run(args)
