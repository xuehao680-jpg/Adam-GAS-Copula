"""Copula log densities, scores and PIT transformations."""

import math
import numpy as np
from numba import njit
from scipy.stats import norm, t
from .margins import protocol


@njit(cache=True, fastmath=False)
def _elliptical_log_density_score(
    u: float,
    v: float,
    state: float,
    nu: float,
) -> tuple[float, float]:
    """Gaussian (nu == -1 sentinel) or Student-t copula density + score."""
    rho = 0.995 * math.tanh(state)
    drho = 0.995 * (1.0 - math.tanh(state) ** 2)
    denominator = 1.0 - rho * rho
    x, y = u, v  # Already transformed by SciPy, ordinary t scale.
    numerator = x * x - 2.0 * rho * x * y + y * y
    quadratic = numerator / denominator
    d_quadratic = (-2.0 * x * y * denominator + 2.0 * rho * numerator) / (denominator * denominator)
    if nu < 0.0:
        log_density = -0.5 * math.log(denominator) - 0.5 * quadratic + 0.5 * (x * x + y * y)
        derivative_rho = rho / denominator - 0.5 * d_quadratic
    else:
        log_joint_constant = (
            math.lgamma((nu + 2.0) / 2.0)
            - math.lgamma(nu / 2.0)
            - math.log(nu * math.pi)
            - 0.5 * math.log(denominator)
        )
        log_marginal_x = (
            math.lgamma((nu + 1.0) / 2.0)
            - math.lgamma(nu / 2.0)
            - 0.5 * math.log(nu * math.pi)
            - 0.5 * (nu + 1.0) * math.log1p(x * x / nu)
        )
        log_marginal_y = (
            math.lgamma((nu + 1.0) / 2.0)
            - math.lgamma(nu / 2.0)
            - 0.5 * math.log(nu * math.pi)
            - 0.5 * (nu + 1.0) * math.log1p(y * y / nu)
        )
        log_density = (
            log_joint_constant
            - 0.5 * (nu + 2.0) * math.log1p(quadratic / nu)
            - log_marginal_x
            - log_marginal_y
        )
        derivative_rho = rho / denominator - 0.5 * (nu + 2.0) * d_quadratic / (nu + quadratic)
    score = derivative_rho * drho
    if not math.isfinite(log_density) or not math.isfinite(score):
        raise FloatingPointError("elliptical copula produced a non-finite value")
    return log_density, score


@njit(cache=True, fastmath=False)
def _clayton_log_density_score(
    u: float,
    v: float,
    state: float,
) -> tuple[float, float]:
    # softplus in the same branch form as families._softplus
    if state > 0.0:
        soft = state + math.log1p(math.exp(-state))
    else:
        soft = math.log1p(math.exp(state))
    theta = protocol.CLAYTON_THETA_MIN + soft
    dtheta = 1.0 / (1.0 + math.exp(-state))
    log_u = math.log(u)
    log_v = math.log(v)
    u_power = math.exp(-theta * log_u)
    v_power = math.exp(-theta * log_v)
    aggregate = u_power + v_power - 1.0
    log_aggregate = math.log(aggregate)
    log_density = (
        math.log1p(theta) - (1.0 + theta) * (log_u + log_v) - (2.0 + 1.0 / theta) * log_aggregate
    )
    d_aggregate = -log_u * u_power - log_v * v_power
    derivative_theta = (
        1.0 / (1.0 + theta)
        - (log_u + log_v)
        - (2.0 + 1.0 / theta) * d_aggregate / aggregate
        + (1.0 / (theta * theta)) * log_aggregate
    )
    score = derivative_theta * dtheta
    if not math.isfinite(log_density) or not math.isfinite(score):
        raise FloatingPointError("Clayton copula produced a non-finite value")
    return log_density, score


def prepare(pit_pairs, family, df=8.0):
    pairs = np.asarray(pit_pairs, dtype=float)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) == 0 or not np.isfinite(pairs).all():
        raise ValueError("finite nonempty two-column PIT required")
    if ((pairs <= 0) | (pairs >= 1)).any():
        raise ValueError("PIT outside (0,1)")
    pairs = np.clip(pairs, 1e-10, 1 - 1e-10)
    if family == "gaussian":
        coords = norm.ppf(pairs)
        family_id = 0
    elif family == "student_t":
        if df not in protocol.STUDENT_T_DF_GRID:
            raise ValueError("df outside protocol")
        coords = t.ppf(pairs, df)
        family_id = 1
    elif family == "clayton":
        coords = pairs.copy()
        family_id = 2
    else:
        raise ValueError("unsupported family")
    if not np.isfinite(coords).all():
        raise FloatingPointError("nonfinite quantile")
    return family_id, float(df), np.ascontiguousarray(coords)
