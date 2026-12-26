from __future__ import annotations
import math, json
import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import chi2
from .annual import MODELS, ADAMS

GAS = "current_score_gas"
ALPHAS = (0.05, 0.01)
METRICS = ("QLIKE", "MAE", "MSE")


def hac_lag(n: int) -> int:
    return min(max(0, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))), max(0, n - 1))


def hac_dm_one_sided(loss_difference: np.ndarray) -> tuple[float, float, float, int, str]:
    """H0 mean(leverage-control)=0; alternative is leverage lower loss."""
    diff = np.asarray(loss_difference, dtype=float)
    if len(diff) < 2 or not np.isfinite(diff).all():
        raise ValueError("HAC-DM requires at least two finite paired losses")
    lag = hac_lag(len(diff))
    mean = float(diff.mean())
    centered = diff - mean
    lrv = float(np.mean(centered * centered))
    for step in range(1, lag + 1):
        # Frozen validator convention: every autocovariance has denominator n.
        covariance = float(np.dot(centered[step:], centered[:-step]) / len(diff))
        lrv += 2.0 * (1.0 - step / (lag + 1.0)) * covariance
    lrv = max(lrv, 0.0)
    if lrv <= 1e-14:
        if abs(mean) <= 1e-14:
            return 0.0, 0.5, lrv, lag, "zero_long_run_variance_equal_mean"
        statistic = float(np.sign(mean) * np.inf)
        return (
            statistic,
            float(stats.norm.cdf(statistic)),
            lrv,
            lag,
            "zero_long_run_variance_nonzero_mean",
        )
    statistic = float(mean / np.sqrt(lrv / len(diff)))
    return statistic, float(stats.norm.cdf(statistic)), lrv, lag, "regular"


def binary_log_likelihood(successes: int, total: int, probability: float) -> float:
    if total == 0:
        return 0.0
    if probability <= 0.0:
        return 0.0 if successes == 0 else -math.inf
    if probability >= 1.0:
        return 0.0 if successes == total else -math.inf
    return successes * math.log(probability) + (total - successes) * math.log1p(-probability)


def calibration_tests(
    hits: np.ndarray, quantile: np.ndarray, alpha: float
) -> dict[str, float | int]:
    indicator = np.asarray(hits, dtype=int)
    q = np.asarray(quantile, dtype=float)
    n = len(indicator)
    require(0.0 < alpha < 1.0, "Invalid alpha for calibration")
    require(
        n >= 6 and np.isin(indicator, (0, 1)).all() and np.isfinite(q).all(),
        "Invalid calibration inputs",
    )
    count = int(indicator.sum())
    coverage_lr = max(
        0.0,
        -2.0
        * (binary_log_likelihood(count, n, alpha) - binary_log_likelihood(count, n, count / n)),
    )
    n00 = int(np.sum((indicator[:-1] == 0) & (indicator[1:] == 0)))
    n01 = int(np.sum((indicator[:-1] == 0) & (indicator[1:] == 1)))
    n10 = int(np.sum((indicator[:-1] == 1) & (indicator[1:] == 0)))
    n11 = int(np.sum((indicator[:-1] == 1) & (indicator[1:] == 1)))
    transitions = n - 1
    require(transitions >= 1, "Christoffersen independence requires at least two observations")
    common = (n01 + n11) / transitions
    restricted = binary_log_likelihood(n01 + n11, transitions, common)
    unrestricted = binary_log_likelihood(n01, n00 + n01, n01 / (n00 + n01) if n00 + n01 else 0.0)
    unrestricted += binary_log_likelihood(n11, n10 + n11, n11 / (n10 + n11) if n10 + n11 else 0.0)
    independence_lr = max(0.0, -2.0 * (restricted - unrestricted))
    conditional_coverage_lr = coverage_lr + independence_lr
    h = indicator.astype(float) - alpha
    target = h[4:]
    design = np.column_stack((np.ones(n - 4), h[3:-1], h[2:-2], h[1:-3], h[:-4], q[4:]))
    singular_values = np.linalg.svd(design, compute_uv=False)
    largest_singular_value = float(singular_values[0]) if len(singular_values) else 0.0
    tolerance = max(design.shape) * np.finfo(float).eps * largest_singular_value
    rank = int(np.sum(singular_values > tolerance))
    require(rank > 0, "DQ design has zero numerical rank")
    fitted = design @ np.linalg.pinv(design, rcond=tolerance / largest_singular_value) @ target
    dq = max(0.0, float(target @ fitted / (alpha * (1.0 - alpha))))
    return {
        "Observations": n,
        "Exceptions": count,
        "Exception_Rate": count / n,
        "Coverage_LR": coverage_lr,
        "Coverage_Pvalue": float(chi2.sf(coverage_lr, 1)),
        "Transition_00": n00,
        "Transition_01": n01,
        "Transition_10": n10,
        "Transition_11": n11,
        "Independence_LR": independence_lr,
        "Independence_Pvalue": float(chi2.sf(independence_lr, 1)),
        "Conditional_Coverage_LR": conditional_coverage_lr,
        "Conditional_Coverage_Pvalue": float(chi2.sf(conditional_coverage_lr, 2)),
        "DQ_Statistic": dq,
        "DQ_Degrees_Freedom": rank,
        "DQ_Rank_Tolerance": tolerance,
        "DQ_Pvalue": float(chi2.sf(dq, rank)),
    }


def require(condition, message):
    if not condition:
        raise ValueError(message)


def losses(y, h):
    # Matches the frozen extended runner: raw positive variance, no QLIKE floor.
    rv = y * y
    return {"QLIKE": np.log(h) + rv / h, "MAE": np.abs(rv - h), "MSE": (rv - h) ** 2}


def adjustment(values, method):
    p = np.asarray(values, dtype=float)
    require(
        len(p) > 0 and np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all(),
        "Invalid multiple-test input",
    )
    order = np.argsort(p)
    if method == "BH":
        ranked = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    elif method == "Holm":
        ranked = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    else:
        raise ValueError(method)
    result = np.empty_like(p)
    result[order] = np.clip(ranked, 0, 1)
    return result


def circular_mean_draws(matrix, replications, seed, chunk=32):
    """Sample all columns with the SAME circular blocks; keep holiday NaNs.

    Each draw computes each column's mean over its sampled available values.
    With a one-column local-trading-day matrix this is a single-market MBB.
    No date, missing cell or market is removed or filled with zero.
    """
    values = np.asarray(matrix, dtype=float)
    require(
        values.ndim == 2 and len(values) >= 6 and not np.isinf(values).any(),
        "Invalid dated loss matrix",
    )
    require(
        np.isfinite(values).sum(axis=0).min() >= 6, "Too few available observations in a market"
    )
    n, columns = values.shape
    block = max(5, int(np.ceil(n ** (1 / 3))))
    rng = np.random.default_rng(seed)
    draws = np.empty((replications, columns))
    for start in range(0, replications, chunk):
        stop = min(start + chunk, replications)
        starts = rng.integers(0, n, size=(stop - start, int(np.ceil(n / block))))
        index = ((starts[..., None] + np.arange(block)) % n).reshape(stop - start, -1)[:, :n]
        sampled = values[index]
        counts = np.isfinite(sampled).sum(axis=1)
        require(
            (counts > 0).all(),
            "A bootstrap draw has no available observations for a market; do not silently discard it",
        )
        draws[start:stop] = np.nansum(sampled, axis=1) / counts
    return np.nanmean(values, axis=0), draws, block


def effect_summary(observed, draws, replications, seed, block, scope):
    # Under H0 each market is centered by its own full-sample mean.
    # Linearity of the equal-market mean makes this exactly draws - observed.
    null = np.asarray(draws) - observed
    return {
        "difference": float(observed),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "MBB_p_two_sided": float((1 + (np.abs(null) >= abs(observed)).sum()) / (replications + 1)),
        "replications": replications,
        "seed": seed,
        "block_length": block,
        "effect_scale": "treatment_minus_control_negative_favors_treatment",
        "bootstrap_scope": scope,
    }


def paired_results(markets, paths, helpers, replications, seed):
    market_rows, global_rows = [], []
    comparisons = [
        (treatment, control) for treatment in ADAMS for control in MODELS if control != treatment
    ]
    for metric in METRICS:
        metric_id = METRICS.index(metric)
        # Actual date union. The same columns within a market share the same
        # availability mask, already checked by read_panel().
        columns = [(market, model) for market in markets for model in MODELS]
        dated = pd.concat(
            [
                paths[market, model, "QLIKE"].set_index("date")[metric].rename((market, model))
                for market, model in columns
            ],
            axis=1,
            sort=True,
        ).sort_index()
        original, global_draws, global_block = circular_mean_draws(
            dated.to_numpy(), replications, seed + 100 * metric_id
        )
        for treatment, control in comparisons:
            t_positions = [columns.index((market, treatment)) for market in markets]
            c_positions = [columns.index((market, control)) for market in markets]
            market_effects = original[t_positions] - original[c_positions]
            observed = float(market_effects.mean())
            draws = (global_draws[:, t_positions] - global_draws[:, c_positions]).mean(axis=1)
            global_rows.append(
                {
                    "metric": metric,
                    "objective": "QLIKE",
                    "selection_mode": "primary_QLIKE_path",
                    "treatment": treatment,
                    "control": control,
                    "markets": len(markets),
                    "markets_lower_loss": int((market_effects < 0).sum()),
                    "union_dates": len(dated),
                    "union_start": str(dated.index.min().date()),
                    "union_end": str(dated.index.max().date()),
                    "market_observations": json.dumps(
                        {market: int(dated[(market, treatment)].count()) for market in markets}
                    ),
                    **effect_summary(
                        observed,
                        draws,
                        replications,
                        seed + 100 * metric_id,
                        global_block,
                        "same_date_union_circular_blocks_all_markets_NaN_holidays_equal_available_market_means",
                    ),
                }
            )
        for pair_id, treatment in enumerate(ADAMS):
            for market_id, market in enumerate(markets):
                t = paths[market, treatment, "QLIKE"][metric].to_numpy()
                c = paths[market, GAS, "QLIKE"][metric].to_numpy()
                local_seed = seed + 1000 + 100 * metric_id + 20 * pair_id + market_id
                mean, draws, block = circular_mean_draws((t - c)[:, None], replications, local_seed)
                statistic, p, lrv, lag, boundary = helpers["hac_dm_one_sided"](t - c)
                market_rows.append(
                    {
                        "metric": metric,
                        "objective": "QLIKE",
                        "selection_mode": "primary_QLIKE_path",
                        "market": market,
                        "treatment": treatment,
                        "control": GAS,
                        "observations": len(t),
                        "treatment_mean": float(t.mean()),
                        "control_mean": float(c.mean()),
                        "relative_improvement_percent_descriptive": (
                            100 * (c.mean() - t.mean()) / c.mean() if metric != "QLIKE" else np.nan
                        ),
                        "treatment_lower_loss": bool(t.mean() < c.mean()),
                        "DM_statistic": statistic,
                        "DM_p_two_sided_auxiliary": min(1.0, 2 * min(p, 1 - p)),
                        "HAC_long_run_variance": lrv,
                        "HAC_lag": lag,
                        "HAC_status": boundary,
                        **effect_summary(
                            float(mean[0]),
                            draws[:, 0],
                            replications,
                            local_seed,
                            block,
                            "local_trading_days_paired_circular_blocks",
                        ),
                    }
                )
    market_table, global_table = pd.DataFrame(market_rows), pd.DataFrame(global_rows)
    for _, indexes in market_table.groupby("metric").groups.items():
        require(len(indexes) == 24, "Adam-versus-GAS market family must contain 24 tests")
        market_table.loc[indexes, "Holm_p_two_sided"] = adjustment(
            market_table.loc[indexes, "MBB_p_two_sided"], "Holm"
        )
        market_table.loc[indexes, "HAC_Holm_p_two_sided_auxiliary"] = adjustment(
            market_table.loc[indexes, "DM_p_two_sided_auxiliary"], "Holm"
        )
        market_table.loc[indexes, "Holm_family_size"] = 24
    for _, indexes in global_table.groupby("metric").groups.items():
        require(len(indexes) == 10, "Global family must contain two Adams times five other models")
        global_table.loc[indexes, "Holm_p_two_sided"] = adjustment(
            global_table.loc[indexes, "MBB_p_two_sided"], "Holm"
        )
        global_table.loc[indexes, "Holm_family_size"] = 10
    return market_table, global_table
