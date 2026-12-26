"""Numba-vectorized H19 Copula filtering kernels for the Phase 2 MC grid.

This module provides a nopython-compiled filter kernel that is numerically
equivalent to `forecasting.filter_copula` (the Python reference path) but
fast enough to run the 500-replication release grid inside the 32-core
budget (spec `thesis-mc-validation` VectorizedBeforeFullMC).

Numerical agreement with the reference path is enforced by
`test_numba_kernels.py` (atol 1e-10 on log densities, scores, and states).

The Student-t quantile is computed by Newton iteration on the t CDF with an
Acklam normal-quantile initial guess; the t CDF uses the continued-fraction
incomplete beta (Numerical Recipes `betacf`). The normal quantile uses the
Acklam rational approximation refined by one Newton step.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from . import protocol


# ---------------------------------------------------------------------------
# Special functions (nopython)
# ---------------------------------------------------------------------------


@njit(cache=True, fastmath=False)
def _acklam_ppf(p: float) -> float:
    """Acklam rational approximation to the standard normal quantile."""
    if p <= 0.0 or p >= 1.0:
        raise ValueError("normal quantile requires 0 < p < 1")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    if p < plow:
        # The C/D rational form evaluates to the (negative) lower-tail
        # quantile directly; Acklam's convention returns it unchanged.
        q = math.sqrt(-2.0 * math.log(p))
        numerator = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        denominator = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        return numerator / denominator
    if p > 1.0 - plow:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        numerator = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        denominator = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        return -numerator / denominator
    q = p - 0.5
    r = q * q
    numerator = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
    denominator = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
    return numerator / denominator


@njit(cache=True, fastmath=False)
def _norm_ppf_refined(p: float) -> float:
    """Normal quantile to ~1e-12 by one Newton step on the Acklam guess."""
    x = _acklam_ppf(p)
    if x > 6.0 or x < -6.0:
        return x
    d = 0.5 * (1.0 + math.erf(x / math.sqrt(2.0))) - p
    pdf = math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    return x - d / pdf


@njit(cache=True, fastmath=False)
def _betacf(a: float, b: float, x: float) -> float:
    """Continued-fraction incomplete beta (Numerical Recipes betacf)."""
    MAX_ITER = 200
    EPS = 3.0e-14
    FPMIN = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAX_ITER + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


@njit(cache=True, fastmath=False)
def _t_tail(x: float, nu: float) -> float:
    """One-sided t tail probability T(x) = P(t >= |x|) = 0.5*I(x).

    Returns 0.5 * I_{xarg}(a, b) with a=nu/2, b=1/2 and
    xarg = nu/(nu+x^2). For xarg >= 0.5 (|x| small) the complement
    I = 1 - I_eps(b, a) with eps = 1 - xarg is used so the continued
    fraction always runs on a small argument where it converges fast.
    """
    if x == 0.0:
        return 0.5
    a = nu / 2.0
    b = 0.5
    xarg = nu / (nu + x * x)
    if xarg <= 0.0:
        return 0.0 if x > 0.0 else 0.5
    if xarg >= 1.0:
        return 0.5
    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    if xarg < 0.5:
        term = math.exp(a * math.log(xarg) + b * math.log1p(-xarg) - math.log(a) - log_beta)
        return 0.5 * term * _betacf(a, b, xarg)
    eps = 1.0 - xarg
    term = math.exp(b * math.log(eps) + a * math.log1p(-eps) - math.log(b) - log_beta)
    return 0.5 * (1.0 - term * _betacf(b, a, eps))


@njit(cache=True, fastmath=False)
def _t_pdf(x: float, nu: float) -> float:
    """Student-t density."""
    logc = math.lgamma((nu + 1.0) / 2.0) - math.lgamma(nu / 2.0) - 0.5 * math.log(nu * math.pi)
    return math.exp(logc - 0.5 * (nu + 1.0) * math.log1p(x * x / nu))


@njit(cache=True, fastmath=False)
def _t_ppf(p: float, nu: float) -> float:
    """Student-t quantile by bounded Newton iteration on the tail form.

    For p <= 0.5 the root is x <= 0 and F(x) = 0.5*I = _t_tail(x); for
    p > 0.5 the root is x > 0 and 1 - F(x) = _t_tail(x). Solving the tail
    form avoids 1 - F catastrophic cancellation at the tails.
    """
    if p <= 0.0 or p >= 1.0:
        raise ValueError("student quantile requires 0 < p < 1")
    x = _norm_ppf_refined(p)
    if nu > 60.0:
        return x
    # The tail function is even in x; the sign is fixed by p and Newton
    # iterates on |x| only (otherwise the even symmetry attracts the root
    # to the wrong side).
    sign = 1.0 if p > 0.5 else -1.0
    target = p if p <= 0.5 else 1.0 - p
    absx = abs(x)
    for _ in range(24):
        tail = _t_tail(absx, nu)
        f = tail - target
        df = _t_pdf(absx, nu)
        if not math.isfinite(df) or df <= 0.0:
            break
        # d tail / d absx = -pdf, so the Newton update is absx += f/pdf.
        step = f / df
        if abs(step) > 2.0:
            step = 2.0 if step > 0.0 else -2.0
        absx += step
        if absx < 0.0:
            absx = 0.0
        if abs(step) < 1e-13 * max(1.0, absx):
            break
    return sign * absx


# ---------------------------------------------------------------------------
# Copula densities (nopython)
# ---------------------------------------------------------------------------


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
    if nu < 0.0:
        x = _norm_ppf_refined(u)
        y = _norm_ppf_refined(v)
    else:
        x = _t_ppf(u, nu)
        y = _t_ppf(v, nu)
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


# ---------------------------------------------------------------------------
# Filter kernel
# ---------------------------------------------------------------------------


@njit(cache=True, fastmath=False)
def _filter_kernel(
    family_id: int,
    model_id: int,
    u: np.ndarray,
    v: np.ndarray,
    omega: float,
    beta: float,
    gamma: float,
    nu: float,
    g0: float,
    m0: float,
    v0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compiled filter: returns (states, dependence, log_densities, scores).

    family_id: 0=gaussian, 1=student_t, 2=clayton
    model_id: 0=static, 1=gas, 2=gas_adam
    states has shape (n+1, 4) with columns (g, m, v, step) matching the
    reference CopulaFilterResult state path.
    """
    n = len(u)
    states = np.empty((n + 1, 4), dtype=np.float64)
    dependence = np.empty(n, dtype=np.float64)
    log_densities = np.empty(n, dtype=np.float64)
    scores = np.empty(n, dtype=np.float64)
    g = g0
    m = m0
    moment_v = v0
    step = 0
    states[0, 0] = g
    states[0, 1] = m
    states[0, 2] = moment_v
    states[0, 3] = 0.0
    clip = protocol.SCORE_CLIP
    b1 = protocol.ADAM_BETA1
    b2 = protocol.ADAM_BETA2
    eps = protocol.ADAM_EPSILON
    s_min = protocol.STATE_MIN
    s_max = protocol.STATE_MAX
    for i in range(n):
        state = g
        if family_id == 2:
            dependence[i] = 1e-4 + math.log1p(math.exp(state))
        else:
            dependence[i] = 0.995 * math.tanh(state)
        if family_id == 0:
            ld, score = _elliptical_log_density_score(u[i], v[i], state, -1.0)
        elif family_id == 1:
            ld, score = _elliptical_log_density_score(u[i], v[i], state, nu)
        else:
            ld, score = _clayton_log_density_score(u[i], v[i], state)
        log_densities[i] = ld
        scores[i] = score
        if model_id == 1:
            next_g = omega + beta * g + gamma * score
            step += 1
        elif model_id == 2:
            clipped = max(-clip, min(clip, score))
            step += 1
            moment = b1 * m + (1.0 - b1) * clipped
            second = b2 * moment_v + (1.0 - b2) * clipped * clipped
            corrected_moment = moment / (1.0 - b1**step)
            corrected_second = second / (1.0 - b2**step)
            innovation = corrected_moment / (math.sqrt(corrected_second) + eps)
            next_g = omega + beta * g + gamma * innovation
            m = moment
            moment_v = second
        else:
            next_g = g
        if not math.isfinite(next_g) or not s_min <= next_g <= s_max:
            raise FloatingPointError("Copula transition left the frozen state domain")
        g = next_g
        states[i + 1, 0] = g
        states[i + 1, 1] = m
        states[i + 1, 2] = moment_v
        states[i + 1, 3] = float(step)
    return states, dependence, log_densities, scores


@njit(cache=True, fastmath=False)
def _downside_filter_kernel(
    family_id: int,
    u: np.ndarray,
    v: np.ndarray,
    z_a: np.ndarray,
    z_b: np.ndarray,
    omega: float,
    beta: float,
    gamma: float,
    delta_c: float,
    nu: float,
    g0: float,
    m0: float,
    v0: float,
    signal_mode_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compiled lagged-downside filter: states, dependence, log densities,
    scores, and the bounded downside signal path consumed.

    Matches `filter_downside_copula` numerically (same frozen recursions;
    the Adam normalization and the delta_c * signal term follow
    `gas_adam_downside_step`). family_id as in `_filter_kernel`;
    signal_mode_id: 0=joint, 1=anchor. States shape (n+1, 4).
    """
    n = len(u)
    states = np.empty((n + 1, 4), dtype=np.float64)
    dependence = np.empty(n, dtype=np.float64)
    log_densities = np.empty(n, dtype=np.float64)
    scores = np.empty(n, dtype=np.float64)
    signals = np.empty(n, dtype=np.float64)
    g = g0
    m = m0
    moment_v = v0
    step = 0
    states[0, 0] = g
    states[0, 1] = m
    states[0, 2] = moment_v
    states[0, 3] = 0.0
    clip = protocol.SCORE_CLIP
    b1 = protocol.ADAM_BETA1
    b2 = protocol.ADAM_BETA2
    eps = protocol.ADAM_EPSILON
    s_min = protocol.STATE_MIN
    s_max = protocol.STATE_MAX
    downside_clip = 10.0  # downside_protocol.DOWNSIDE_CLIP
    for i in range(n):
        state = g
        if family_id == 2:
            dependence[i] = 1e-4 + math.log1p(math.exp(state))
        else:
            dependence[i] = 0.995 * math.tanh(state)
        if family_id == 0:
            ld, score = _elliptical_log_density_score(u[i], v[i], state, -1.0)
        elif family_id == 1:
            ld, score = _elliptical_log_density_score(u[i], v[i], state, nu)
        else:
            ld, score = _clayton_log_density_score(u[i], v[i], state)
        log_densities[i] = ld
        scores[i] = score
        a_signal = max(-z_a[i], 0.0)
        b_signal = max(-z_b[i], 0.0)
        a_signal = min(a_signal, downside_clip)
        b_signal = min(b_signal, downside_clip)
        if signal_mode_id == 0:
            signal = min(a_signal, b_signal)
        else:
            signal = a_signal
        signals[i] = signal
        clipped = max(-clip, min(clip, score))
        step += 1
        moment = b1 * m + (1.0 - b1) * clipped
        second = b2 * moment_v + (1.0 - b2) * clipped * clipped
        corrected_moment = moment / (1.0 - b1**step)
        corrected_second = second / (1.0 - b2**step)
        innovation = corrected_moment / (math.sqrt(corrected_second) + eps)
        next_g = omega + beta * g + gamma * innovation + delta_c * signal
        if not math.isfinite(next_g) or not s_min <= next_g <= s_max:
            raise FloatingPointError("downside Copula transition left the frozen state domain")
        g = next_g
        m = moment
        moment_v = second
        states[i + 1, 0] = g
        states[i + 1, 1] = m
        states[i + 1, 2] = moment_v
        states[i + 1, 3] = float(step)
    return states, dependence, log_densities, scores, signals


@njit(cache=True, fastmath=False)
def _filter_kernel_hp(
    family_id: int,
    model_id: int,
    u: np.ndarray,
    v: np.ndarray,
    omega: float,
    beta: float,
    gamma: float,
    nu: float,
    g0: float,
    m0: float,
    v0: float,
    b1: float,
    b2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compiled filter with explicit Adam moments (hyperparameter sensitivity).

    Identical recursions to `_filter_kernel` except beta1/beta2 are runtime
    parameters instead of the frozen protocol constants. Used only by the
    hyperparameter-sensitivity experiment; the frozen kernel is untouched.
    """
    n = len(u)
    states = np.empty((n + 1, 4), dtype=np.float64)
    dependence = np.empty(n, dtype=np.float64)
    log_densities = np.empty(n, dtype=np.float64)
    scores = np.empty(n, dtype=np.float64)
    g = g0
    m = m0
    moment_v = v0
    step = 0
    states[0, 0] = g
    states[0, 1] = m
    states[0, 2] = moment_v
    states[0, 3] = 0.0
    clip = protocol.SCORE_CLIP
    eps = protocol.ADAM_EPSILON
    s_min = protocol.STATE_MIN
    s_max = protocol.STATE_MAX
    for i in range(n):
        state = g
        if family_id == 2:
            dependence[i] = 1e-4 + math.log1p(math.exp(state))
        else:
            dependence[i] = 0.995 * math.tanh(state)
        if family_id == 0:
            ld, score = _elliptical_log_density_score(u[i], v[i], state, -1.0)
        elif family_id == 1:
            ld, score = _elliptical_log_density_score(u[i], v[i], state, nu)
        else:
            ld, score = _clayton_log_density_score(u[i], v[i], state)
        log_densities[i] = ld
        scores[i] = score
        if model_id == 1:
            next_g = omega + beta * g + gamma * score
            step += 1
        elif model_id == 2:
            clipped = max(-clip, min(clip, score))
            step += 1
            moment = b1 * m + (1.0 - b1) * clipped
            second = b2 * moment_v + (1.0 - b2) * clipped * clipped
            corrected_moment = moment / (1.0 - b1**step)
            corrected_second = second / (1.0 - b2**step)
            innovation = corrected_moment / (math.sqrt(corrected_second) + eps)
            next_g = omega + beta * g + gamma * innovation
            m = moment
            moment_v = second
        else:
            next_g = g
        if not math.isfinite(next_g) or not s_min <= next_g <= s_max:
            raise FloatingPointError("Copula transition left the frozen state domain")
        g = next_g
        states[i + 1, 0] = g
        states[i + 1, 1] = m
        states[i + 1, 2] = moment_v
        states[i + 1, 3] = float(step)
    return states, dependence, log_densities, scores
