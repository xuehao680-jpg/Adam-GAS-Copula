"""Explicit date-index hypothetical portfolios, without fabricated timestamps.

Holdings are generated independently of risk models. Missing forecasts keep
their return intervals, costs and wealth; they do not become invented forecasts.
The original portfolio_daily strict-timestamp runner is unchanged.
"""

import math, re
import numpy as np
import pandas as pd
from .portfolio_core import (
    trade_fraction,
    hold_day,
    inverse_volatility_anchor,
    uniform_pairs,
    conditional_portfolio_draws,
    empirical_risk,
    crra_from_net_log_returns,
)
from .portfolio_daily import fz0


def dates(frame, columns):
    for column in columns:
        if column not in frame:
            raise ValueError("missing date column: " + column)
        if any(
            not isinstance(x, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", x)
            for x in frame[column]
        ):
            raise ValueError("historical dates must be ISO dates without times or zones")
        parsed = pd.to_datetime(frame[column], format="%Y-%m-%d", errors="raise")
        if parsed.isna().any():
            raise ValueError("missing historical date")


def holdings(intervals, *, evaluation_start, rule, cost_bps, valuation_mode):
    if valuation_mode != "historical_date_index":
        raise ValueError("explicit historical_date_index mode required")
    if rule not in ["equal", "inverse_volatility"]:
        raise ValueError("allocation rule not implemented")
    f = intervals.copy().reset_index(drop=True)
    dates(f, ["start_date", "end_date"])
    if (
        not f.start_date.is_monotonic_increasing
        or f.start_date.duplicated().any()
        or (f.end_date <= f.start_date).any()
    ):
        raise ValueError("invalid chronological intervals")
    if len(f) > 1 and not np.array_equal(f.end_date.iloc[:-1], f.start_date.iloc[1:]):
        raise ValueError("interval gap or overlap")
    if not isinstance(evaluation_start, int) or not 0 <= evaluation_start < len(f):
        raise ValueError("invalid evaluation start")
    if rule == "inverse_volatility" and evaluation_start < 250:
        raise ValueError("250 completed intervals required")
    if not f.currency.eq("USD").all():
        raise ValueError("historical portfolio requires USD returns")
    if "return_unit" not in f or not f.return_unit.eq("percent_log_return").all():
        raise ValueError("percent log return units required")
    if (
        "forecast_target" not in f
        or not f.forecast_target.eq("common_interval_usd_index_return").all()
    ):
        raise ValueError("common-interval USD index target required")
    if not np.isfinite(f[["r1", "r2"]].to_numpy(float)).all():
        raise ValueError("finite realized returns required")
    if (
        f[["pair_id", "interval_id"]].isna().any().any()
        or f.pair_id.nunique() != 1
        or f.interval_id.duplicated().any()
    ):
        raise ValueError("one pair and unique interval IDs required")
    previous = None
    last_month = None
    rows = []
    log_wealth = 0.0
    for i in range(evaluation_start, len(f)):
        x = f.iloc[i]
        month = x.start_date[:7]
        rebalance = previous is None or month != last_month
        if rebalance:
            weight = (
                0.5
                if rule == "equal"
                else inverse_volatility_anchor(f.iloc[i - 250 : i][["r1", "r2"]].to_numpy())
            )
            eta, turnover = trade_fraction(previous, weight, cost_bps)
        else:
            weight = float(previous[0])
            eta = 1.0
            turnover = 0.0
        net, after = hold_day([x.r1, x.r2], weight, eta)
        gross, _ = hold_day([x.r1, x.r2], weight)
        log_wealth += net / 100
        rows.append(
            dict(
                pair_id=x.pair_id,
                interval_id=x.interval_id,
                start_date=x.start_date,
                end_date=x.end_date,
                currency="USD",
                return_unit="percent_log_return",
                forecast_target="common_interval_usd_index_return",
                valuation_mode=valuation_mode,
                timing_evidence="date_order_only",
                real_time_availability_verified=False,
                instrument_scope="hypothetical_index_portfolio",
                rule=rule,
                cost_bps=cost_bps,
                rebalance=rebalance,
                initial_purchase=previous is None,
                weight_before=float(previous[0]) if previous is not None else np.nan,
                weight=weight,
                weight_after=float(after[0]),
                retained=eta,
                turnover=turnover,
                cost_fraction=1 - eta,
                gross_log_return=gross,
                net_log_return=net,
                net_log_wealth=log_wealth,
                net_wealth=math.exp(log_wealth),
            )
        )
        previous = after
        last_month = month
    return pd.DataFrame(rows)


def score(ledger, forecasts, *, valuation_mode, draws=4096, seed=20260808):
    if (
        valuation_mode != "historical_date_index"
        or not ledger.valuation_mode.eq(valuation_mode).all()
    ):
        raise ValueError("explicit historical mode and ledger required")
    f = forecasts.copy()
    keys = ["pair_id", "interval_id", "start_date", "end_date"]
    dates(f, ["start_date", "end_date"])
    if f.duplicated(["pair_id", "interval_id"]).any():
        raise ValueError("duplicate forecast interval")
    unknown = f.merge(ledger[keys], on=keys, how="left", indicator=True)
    if unknown._merge.ne("both").any():
        raise ValueError("forecast refers to a different interval")
    for forbidden in ["forecast_asof", "start", "end"]:
        if forbidden in f:
            raise ValueError("do not mix timestamp claims into historical forecasts")
    good = f.forecast_status.eq("PASS")
    state_columns = ["margin1_state_end_date", "margin2_state_end_date", "copula_state_end_date"]
    cutoff_columns = [
        "margin1_calibration_end_date",
        "margin2_calibration_end_date",
        "copula_calibration_end_date",
    ]
    g = f.loc[good]
    if not g.empty:
        required = (
            state_columns
            + cutoff_columns
            + [
                "state_information_end_date",
                "currency",
                "return_unit",
                "forecast_target",
                "family",
                "df",
                "distribution1",
                "distribution2",
                "mu1",
                "mu2",
                "h1",
                "h2",
                "shape1",
                "shape2",
                "dependence_before_return",
                "model_id",
                "parameter_year",
                "model_selection_end_date",
                "index_version1",
                "index_version2",
            ]
        )
        missing = [c for c in required if c not in g]
        if missing:
            raise ValueError("missing successful prediction fields: " + str(missing))
        dates(g, state_columns + cutoff_columns + ["state_information_end_date"])
        known_selection = g.model_selection_end_date.notna()
        dates(g.loc[known_selection], ["model_selection_end_date"])
        if (
            g.loc[known_selection, "model_selection_end_date"]
            > g.loc[known_selection, "start_date"]
        ).any():
            raise ValueError("model selection uses future observations")
        if (~known_selection).any() and (
            "selection_scope" not in g
            or not g.loc[~known_selection, "selection_scope"]
            .eq("historical_research_selection_date_unknown")
            .all()
        ):
            raise ValueError("unknown selection date requires explicit historical research scope")
        if not g.currency.eq("USD").all():
            raise ValueError("prediction currency mismatch")
        if (
            not g.return_unit.eq("percent_log_return").all()
            or not g.forecast_target.eq("common_interval_usd_index_return").all()
        ):
            raise ValueError("prediction units or target mismatch")
        years = pd.to_numeric(g.parameter_year, errors="raise")
        if not years.eq(g.end_date.str[:4].astype(int)).all():
            raise ValueError("parameter year differs from evaluation year")
        if not g.state_information_end_date.eq(g[state_columns].max(axis=1)).all():
            raise ValueError("aggregate state cutoff mismatch")
        for state, cal in zip(state_columns, cutoff_columns):
            if (g[state] > g.start_date).any() or (g[cal] > g[state]).any():
                raise ValueError("future state or parameter data")
        for col in [
            "margin1_source",
            "margin2_source",
            "copula_source",
            "selection_scope",
            "source_status",
            "model_id",
            "index_version1",
            "index_version2",
        ]:
            if col not in g or g[col].isna().any() or g[col].astype(str).str.strip().eq("").any():
                raise ValueError("missing provenance: " + col)
        if not np.isfinite(
            g[
                ["mu1", "mu2", "h1", "h2", "shape1", "shape2", "dependence_before_return", "df"]
            ].to_numpy(float)
        ).all():
            raise ValueError("nonfinite successful prediction")
        if (g[["h1", "h2"]] <= 0).any().any():
            raise ValueError("nonpositive successful variance")
    # No prediction column may overwrite realized holdings or wealth.
    overlap = (
        (set(f.columns) & set(ledger.columns))
        - set(keys)
        - {"currency", "return_unit", "forecast_target"}
    )
    if overlap:
        raise ValueError("forecast overwrites ledger columns: " + str(sorted(overlap)))
    merged = ledger.merge(
        f.drop(columns=["currency", "return_unit", "forecast_target"], errors="ignore"),
        on=keys,
        how="left",
        validate="one_to_one",
    )
    base = uniform_pairs(draws, seed)
    rows = []
    for _, x in merged.iterrows():
        row = x.to_dict()
        status = row.get("forecast_status")
        for alpha in [1, 5]:
            for metric in ["var", "es", "fz0"]:
                row[f"{metric}_{alpha}"] = np.nan
            row[f"fz0_status_{alpha}"] = "FORECAST_UNAVAILABLE"
        status = "MISSING_FORECAST" if pd.isna(status) else str(status)
        row["forecast_status"] = status
        if status == "PASS":
            try:
                samples = conditional_portfolio_draws(
                    base,
                    x.family,
                    x.dependence_before_return,
                    x.df,
                    [x.mu1, x.mu2],
                    [x.h1, x.h2],
                    [(x.distribution1, x.shape1), (x.distribution2, x.shape2)],
                    x.weight,
                    x.retained,
                    dependence_scale="parameter",
                )
                for alpha in [1, 5]:
                    q, e = empirical_risk(samples, alpha / 100)
                    row[f"var_{alpha}"] = q
                    row[f"es_{alpha}"] = e
                    try:
                        row[f"fz0_{alpha}"] = fz0(x.net_log_return, q, e, alpha / 100)
                        row[f"fz0_status_{alpha}"] = "OK"
                    except ValueError:
                        row[f"fz0_status_{alpha}"] = "OUTSIDE_SCORE_DOMAIN"
            except (ValueError, FloatingPointError, OverflowError) as exc:
                row["forecast_status"] = "RISK_COMPUTATION_FAILED"
                row["risk_failure_reason"] = repr(exc)
        row["draws"] = draws
        row["seed"] = seed
        rows.append(row)
    result = pd.DataFrame(rows)
    summary = dict(
        observations=len(result),
        net_log_wealth=float(result.net_log_wealth.iloc[-1]),
        utility=crra_from_net_log_returns(result.net_log_return.to_numpy()),
        forecast_statuses=result.forecast_status.value_counts().to_dict(),
        scope="Historical-date hypothetical USD index portfolio; date order checked, real-time availability and trade execution not verified.",
    )
    return result, summary
