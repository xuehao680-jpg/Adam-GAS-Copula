"""Research copy: self-financing holdings and conditional risk primitives.

Inputs are percent log returns. All weights refer to asset 1 (S&P 500).
This module does not fit models or certify input timestamps.
"""

import math
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, gammaln
from scipy.stats import norm, t, gennorm, qmc


def weights_pair(weight):
    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("weight must lie in [0,1]")
    return np.array([weight, 1 - weight], dtype=float)


def trade_fraction(previous_weights, target_weight, cost_bps):
    """Return retained wealth and traded notional / pre-trade wealth.

    None means initial cash. Cost is charged on purchases plus sales.
    Solve eta + c * sum(abs(eta * target - previous)) = 1.
    """
    target = weights_pair(target_weight)
    if not np.isfinite(cost_bps) or not 0 <= cost_bps < 10000:
        raise ValueError("invalid cost")
    old = np.zeros(2) if previous_weights is None else np.asarray(previous_weights, dtype=float)
    if old.shape != (2,) or not np.isfinite(old).all() or (old < 0).any():
        raise ValueError("invalid prior holdings")
    if previous_weights is not None and not np.isclose(old.sum(), 1, atol=1e-12):
        raise ValueError("prior weights must sum to one")
    c = cost_bps / 10000
    eta = (
        1.0
        if c == 0
        else brentq(lambda e: e + c * np.abs(e * target - old).sum() - 1, 0.0, 1.0, xtol=1e-14)
    )
    turnover = float(np.abs(eta * target - old).sum())
    return eta, turnover


def log_portfolio_return(log_returns, weight, retained=1.0):
    """Exact percent log return of a two-asset portfolio, after costs."""
    x = np.asarray(log_returns, dtype=float)
    w = weights_pair(weight)
    if x.shape[-1] != 2 or not np.isfinite(x).all() or not 0 < retained <= 1:
        raise ValueError("invalid returns or retained wealth")
    lw = np.full(2, -np.inf)
    np.log(w, out=lw, where=w > 0)
    return 100 * (math.log(retained) + logsumexp(x / 100 + lw, axis=-1))


def hold_day(log_returns, weight, retained=1.0):
    x = np.asarray(log_returns, dtype=float)
    if x.shape != (2,):
        raise ValueError("one date required")
    result = float(log_portfolio_return(x, weight, retained))
    w = weights_pair(weight)
    lw = np.full(2, -np.inf)
    np.log(w, out=lw, where=w > 0)
    growth = lw + x / 100
    drift = np.exp(growth - logsumexp(growth))
    return result, drift


def inverse_volatility_anchor(history):
    x = np.asarray(history, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("two-column prior history required")
    sigma = np.std(x, axis=0)
    if (sigma <= 0).any():
        raise ValueError("zero volatility cannot define inverse weights")
    return float(sigma[1] / sigma.sum())


def uniform_pairs(n=4096, seed=20260808):
    if n < 2:
        raise ValueError("at least two draws required")
    return qmc.Halton(d=2, scramble=True, seed=seed).random(n)


def copula_pairs(base, family, state, df=8.0):
    """Legacy latent-state input; convert exactly once."""
    if not np.isfinite(state):
        raise ValueError("invalid state")
    dependence = 1e-4 + np.logaddexp(0, state) if family == "clayton" else 0.995 * np.tanh(state)
    return copula_pairs_from_parameter(base, family, dependence, df)


def copula_pairs_from_parameter(base, family, dependence, df=8.0):
    """Sample using actual rho/theta stored in annual prediction files."""
    base = np.asarray(base, dtype=float)
    if (
        base.ndim != 2
        or base.shape[1] != 2
        or not np.isfinite(base).all()
        or ((base <= 0) | (base >= 1)).any()
    ):
        raise ValueError("two interior uniform coordinates required")
    if not np.isfinite(dependence):
        raise ValueError("invalid dependence parameter")
    if family == "clayton":
        if dependence <= 0:
            raise ValueError("theta must be positive")
    elif family in ["gaussian", "student_t"]:
        if abs(dependence) >= 1:
            raise ValueError("rho must lie in (-1,1)")
    else:
        raise ValueError("unknown family")
    u, p = base.T
    rho = dependence
    if family == "gaussian":
        v = norm.cdf(rho * norm.ppf(u) + math.sqrt(1 - rho * rho) * norm.ppf(p))
    elif family == "student_t":
        if not np.isfinite(df) or df <= 2:
            raise ValueError("invalid df")
        x = t.ppf(u, df)
        v = t.cdf(
            rho * x + np.sqrt((df + x * x) * (1 - rho * rho) / (df + 1)) * t.ppf(p, df + 1), df
        )
    elif family == "clayton":
        theta = dependence
        # Factor u**(-theta) before subtracting to avoid overflow.
        v = u * np.exp(
            -np.log(np.expm1(-theta / (1 + theta) * np.log(p)) + np.exp(theta * np.log(u))) / theta
        )
    else:
        raise ValueError("unknown family")
    if not np.isfinite(v).all() or ((v <= 0) | (v >= 1)).any():
        raise FloatingPointError("conditional PIT reached numerical boundary")
    return np.column_stack([u, v])


def margin_inverse(p, distribution, shape):
    if not np.isfinite(shape):
        raise ValueError("invalid shape")
    if distribution == "normal" and shape == 0:
        return norm.ppf(p)
    if distribution in ("t", "student_t") and shape > 2:
        return t.ppf(p, shape) * math.sqrt((shape - 2) / shape)
    if distribution == "ged" and shape > 0:
        return gennorm.ppf(
            p, shape, scale=math.exp(0.5 * (gammaln(1 / shape) - gammaln(3 / shape)))
        )
    raise ValueError("invalid standardized margin")


def conditional_portfolio_draws(
    base,
    family,
    state,
    df,
    means,
    variances,
    margins,
    weight,
    retained=1.0,
    *,
    dependence_scale="latent"
):
    means = np.asarray(means, dtype=float)
    variances = np.asarray(variances, dtype=float)
    if (
        means.shape != (2,)
        or variances.shape != (2,)
        or not np.isfinite(means).all()
        or not np.isfinite(variances).all()
        or (variances <= 0).any()
    ):
        raise ValueError("invalid margins")
    if dependence_scale == "latent":
        uv = copula_pairs(base, family, state, df)
    elif dependence_scale == "parameter":
        uv = copula_pairs_from_parameter(base, family, state, df)
    else:
        raise ValueError("dependence_scale must be latent or parameter")
    z = np.column_stack([margin_inverse(uv[:, i], *margins[i]) for i in range(2)])
    return log_portfolio_return(means + np.sqrt(variances) * z, weight, retained)


def empirical_risk(draws, alpha):
    """Left empirical quantile and integrated quantile ES with fractional mass."""
    x = np.sort(np.asarray(draws, dtype=float))
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or not 0 < alpha < 1:
        raise ValueError("invalid tail sample")
    mass = alpha * len(x)
    k = int(math.floor(mass))
    fraction = mass - k
    q = float(x[math.ceil(mass) - 1])
    es = float((x[:k].sum() + (fraction * x[k] if fraction else 0)) / mass)
    return q, es


def crra_from_net_log_returns(net_log_returns, gamma=3.0):
    x = np.asarray(net_log_returns, dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("invalid utility inputs")
    log_wealth = float(x.sum() / 100)
    return log_wealth if gamma == 1 else math.expm1((1 - gamma) * log_wealth) / (1 - gamma)
