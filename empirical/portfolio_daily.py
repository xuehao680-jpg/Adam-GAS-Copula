"""Chronological portfolio runner for aligned, common-currency input intervals.

Declared timestamps are checked; their provenance must be audited upstream.
No data download, parameter fitting or currency conversion occurs here.
"""

import math
import numpy as np
import pandas as pd
from .portfolio_core import (
    uniform_pairs,
    conditional_portfolio_draws,
    empirical_risk,
    inverse_volatility_anchor,
    trade_fraction,
    hold_day,
    crra_from_net_log_returns,
)


def fz0(y, q, e, alpha):
    if (
        not all(math.isfinite(v) for v in [y, q, e, alpha])
        or not 0 < alpha < 1
        or not e < 0
        or e > q
    ):
        raise ValueError("FZ0 requires finite values, 0<alpha<1 and e<=q with e<0")
    return -(int(y <= q) * (q - y)) / (alpha * e) + q / e + math.log(-e) - 1


def run(
    frame,
    *,
    evaluation_start,
    rule,
    family,
    df,
    margins,
    common_currency,
    cost_bps=10,
    draws=4096,
    seed=20260808,
    dependence_scale="latent",
    margin_source="fixed"
):
    if not common_currency or not isinstance(common_currency, str):
        raise ValueError("common currency must be declared")
    if rule not in ["equal", "inverse_volatility"]:
        raise ValueError("unsupported rule; dependence-based allocation remains separate")
    f = frame.copy().reset_index(drop=True)
    if dependence_scale not in ["latent", "parameter"]:
        raise ValueError("unknown dependence scale")
    dep_column = "state" if dependence_scale == "latent" else "dependence_before_return"
    required = ["start", "end", "forecast_asof", "r1", "r2", "mu1", "mu2", "h1", "h2", dep_column]
    if margin_source == "columns":
        if margins is not None:
            raise ValueError("column margins require margins=None; do not mix sources")
        required += ["distribution1", "shape1", "distribution2", "shape2"]
    elif margin_source != "fixed":
        raise ValueError("unknown margin source")
    if any(c not in f for c in required):
        raise ValueError("missing input columns")
    for c in ["start", "end", "forecast_asof"]:
        if any(pd.Timestamp(value).tzinfo is None for value in f[c]):
            raise ValueError("explicit time zones required; naive dates cannot certify timing")
        f[c] = pd.to_datetime(f[c], utc=True, errors="raise")
        if f[c].isna().any():
            raise ValueError("missing timestamp")
    if not f.start.is_monotonic_increasing or f.start.duplicated().any():
        raise ValueError("intervals must be chronological and unique")
    if (f.end <= f.start).any() or (f.forecast_asof > f.start).any():
        raise ValueError("invalid interval or prediction uses future information")
    if len(f) > 1 and not np.array_equal(f.end.iloc[:-1].to_numpy(), f.start.iloc[1:].to_numpy()):
        raise ValueError("holdings require contiguous completed intervals")
    values = f[["r1", "r2", "mu1", "mu2", "h1", "h2", dep_column]].to_numpy(float)
    if not np.isfinite(values).all() or (f[["h1", "h2"]].to_numpy() <= 0).any():
        raise ValueError("nonfinite inputs or nonpositive variance")
    if not isinstance(evaluation_start, int) or not 0 <= evaluation_start < len(f):
        raise ValueError("invalid evaluation start")
    if rule == "inverse_volatility" and evaluation_start < 250:
        raise ValueError("250 completed intervals required")
    base = uniform_pairs(draws, seed)
    previous = None
    last_month = None
    rows = []
    for i in range(evaluation_start, len(f)):
        x = f.iloc[i]
        month = (x.start.year, x.start.month)
        rebalance = previous is None or month != last_month
        before = float(previous[0]) if previous is not None else None
        if rebalance:
            weight = (
                0.5
                if rule == "equal"
                else inverse_volatility_anchor(f.loc[i - 250 : i - 1, ["r1", "r2"]].to_numpy())
            )
            eta, turnover = trade_fraction(previous, weight, cost_bps)
        else:
            weight = before
            eta = 1.0
            turnover = 0.0
        # Compute distributions before accessing the current realized return.
        current_margins = (
            [(x.distribution1, float(x.shape1)), (x.distribution2, float(x.shape2))]
            if margin_source == "columns"
            else margins
        )
        samples = conditional_portfolio_draws(
            base,
            family,
            float(x[dep_column]),
            df,
            [x.mu1, x.mu2],
            [x.h1, x.h2],
            current_margins,
            weight,
            eta,
            dependence_scale=dependence_scale,
        )
        risk = {a: empirical_risk(samples, a) for a in [0.01, 0.05]}
        realized, after = hold_day([x.r1, x.r2], weight, eta)
        gross, _ = hold_day([x.r1, x.r2], weight)
        row = dict(
            start=x.start.isoformat(),
            end=x.end.isoformat(),
            forecast_asof=x.forecast_asof.isoformat(),
            currency=common_currency,
            dependence_scale=dependence_scale,
            rule=rule,
            rebalance=rebalance,
            weight_before=before,
            initial_purchase=previous is None,
            margin_source=margin_source,
            distribution1=current_margins[0][0],
            shape1=current_margins[0][1],
            distribution2=current_margins[1][0],
            shape2=current_margins[1][1],
            weight=weight,
            weight_after=float(after[0]),
            retained=eta,
            turnover=turnover,
            cost_fraction=1 - eta,
            gross_log_return=gross,
            net_log_return=realized,
        )
        for a, (q, e) in risk.items():
            key = str(int(a * 100))
            row["var_" + key] = q
            row["es_" + key] = e
            try:
                row["fz0_" + key] = fz0(realized, q, e, a)
                row["fz0_status_" + key] = "OK"
            except ValueError:
                row["fz0_" + key] = float("nan")
                row["fz0_status_" + key] = "OUTSIDE_SCORE_DOMAIN"
        rows.append(row)
        previous = after
        last_month = month
    daily = pd.DataFrame(rows)
    return daily, dict(
        observations=len(daily),
        net_log_wealth=float(daily.net_log_return.sum() / 100),
        utility=crra_from_net_log_returns(daily.net_log_return.to_numpy()),
        turnover=float(daily.turnover.sum()),
        score_failures={a: int(daily["fz0_" + a].isna().sum()) for a in ["1", "5"]},
        scope="Computes declared aligned common-currency inputs; actual forecast provenance and tradability need separate verification.",
    )
