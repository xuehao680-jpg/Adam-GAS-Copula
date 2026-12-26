"""New, density-consistent GAS/Adam kernels for the 2026-10-12 extension.

Historical sources are not imported or modified. The density, state bounds,
innovation standardization, moment equations and one-step timing are retained.
The score is the exact derivative of the stabilized density with respect to the
bounded log-variance state. Joint beta1/beta2 restrictions belong to the caller.

State convention: a filter returns the last prediction f[-1] and moments after
the penultimate observation. To predict the first future observation, call
adam_step using the last training observation once. Forecasting then advances
one observation at a time without resetting the update counter.
"""

from __future__ import annotations
import math
import numpy as np

try:
    from numba import njit

    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        def decorate(fn):
            return fn

        return decorate


DENSITY_EPS = 1e-8
GED_DENOM_EPS = 1e-12
STATE_LO = -30.0
STATE_HI = 30.0


@njit(cache=True)
def bounded_f(f):
    return min(max(f, STATE_LO), STATE_HI)


@njit(cache=True)
def ged_lambda(shape):
    """Scale of a zero-mean GED innovation with unit variance."""
    return math.exp(0.5 * (math.lgamma(1.0 / shape) - math.lgamma(3.0 / shape)))


@njit(cache=True)
def expected_absolute_innovation(dist_code, shape, lam):
    if dist_code == 0:
        return math.sqrt(2.0 / math.pi)
    if dist_code == 1:
        return (
            2.0
            * math.sqrt(shape - 2.0)
            * math.exp(math.lgamma((shape + 1.0) / 2.0) - math.lgamma(shape / 2.0))
            / (math.sqrt(math.pi) * (shape - 1.0))
        )
    return lam * math.exp(math.lgamma(2.0 / shape) - math.lgamma(1.0 / shape))


@njit(cache=True)
def density_logpdf(y, f, dist_code, shape, lam):
    """Same stabilized density as the old models, evaluated at bounded f."""
    state = bounded_f(f)
    h = math.exp(state) + DENSITY_EPS
    x = y * y / h
    if dist_code == 0:
        return -0.5 * (math.log(2.0 * math.pi * h) + x)
    if dist_code == 1:
        return (
            math.lgamma((shape + 1.0) / 2.0)
            - math.lgamma(shape / 2.0)
            - 0.5 * math.log(math.pi * (shape - 2.0) * h)
            - 0.5 * (shape + 1.0) * math.log1p(x / (shape - 2.0))
        )
    z = abs(y) / (math.sqrt(h) * lam + GED_DENOM_EPS)
    return (
        math.log(shape)
        - math.log(2.0)
        - math.log(lam)
        - 0.5 * math.log(h)
        - math.lgamma(1.0 / shape)
        - z**shape
    )


@njit(cache=True)
def density_score(y, f, dist_code, shape, lam):
    """Exact d logpdf / d bounded state, including both numerical offsets.

    The +/-30 clipping is part of the state recursion. At the endpoints this is
    the interior/one-sided derivative with respect to that bounded state, not
    the derivative of an outside, clipped argument (which would be zero).
    """
    eh = math.exp(bounded_f(f))
    h = eh + DENSITY_EPS
    chain = eh / h
    x = y * y / h
    if dist_code == 0:
        return chain * 0.5 * (x - 1.0)
    if dist_code == 1:
        return chain * 0.5 * ((shape + 1.0) * x / (shape - 2.0 + x) - 1.0)
    scale = math.sqrt(h) * lam
    denominator = scale + GED_DENOM_EPS
    z = abs(y) / denominator
    return chain * (-0.5 + 0.5 * shape * z**shape * scale / denominator)


@njit(cache=True)
def clipped_score(score, clip_grad, clip_mode_code):
    if clip_mode_code == 0:
        return min(max(score, -clip_grad), clip_grad)
    if clip_mode_code == 1:
        return clip_grad * math.tanh(score / clip_grad)
    if clip_mode_code == 2:
        return clip_grad * score / (clip_grad + abs(score))
    return min(max(score, -1e6), 1e6)


@njit(cache=True)
def adam_step(
    y_previous,
    f_previous,
    m_previous,
    v_previous,
    step_previous,
    omega,
    gamma,
    beta,
    delta,
    positive_delta,
    jump_kappa,
    jump_threshold,
    beta1,
    beta2,
    eps,
    clip_grad,
    distribution_code,
    shape,
    ged_scale,
    clip_mode_code,
    asymmetry_enabled,
):
    """Consume one observed return and predict the next bounded state.

    Returns (next_f, next_m, next_v, next_step). No static parameter guards or
    joint moment restrictions are silently applied. Callers validate inputs.
    """
    ft = bounded_f(f_previous)
    score = density_score(y_previous, ft, distribution_code, shape, ged_scale)
    grad = clipped_score(score, clip_grad, clip_mode_code)
    step = step_previous + 1
    m = beta1 * m_previous + (1.0 - beta1) * grad
    v = beta2 * v_previous + (1.0 - beta2) * grad * grad
    mhat = m / (1.0 - beta1**step)
    vhat = v / (1.0 - beta2**step)
    standardized_abs = abs(y_previous) / (math.sqrt(math.exp(ft)) + 1e-8)
    leverage = 0.0
    if asymmetry_enabled and y_previous < 0.0:
        leverage = min(standardized_abs, 10.0)
    positive_leverage = 0.0
    if positive_delta > 0.0 and y_previous > 0.0:
        positive_leverage = min(standardized_abs, 10.0)
    jump = 0.0
    if jump_kappa > 0.0:
        excess = max(standardized_abs - jump_threshold, 0.0)
        jump = min(excess * excess, 25.0)
    next_f = (
        omega
        + beta * ft
        + gamma * mhat / (math.sqrt(vhat) + eps)
        + delta * leverage
        + positive_delta * positive_leverage
        + jump_kappa * jump
    )
    return bounded_f(next_f), m, v, step


@njit(cache=True)
def enhanced_filter(
    y,
    omega,
    gamma,
    beta,
    delta,
    positive_delta,
    jump_kappa,
    jump_threshold,
    beta1,
    beta2,
    eps,
    clip_grad,
    distribution_code,
    shape,
    ged_scale,
    clip_mode_code,
    asymmetry_enabled,
    stationary_initial,
):
    """Drop-in old-kernel signature; fresh filter with zero initial moments."""
    n = len(y)
    if n == 0:
        raise ValueError("The observed sequence is empty")
    f = np.empty(n, dtype=np.float64)
    f[0] = bounded_f(omega / (1.0 - beta) if stationary_initial else omega)
    m = 0.0
    v = 0.0
    step = 0
    loglik = 0.0
    for t in range(n):
        loglik += density_logpdf(y[t], f[t], distribution_code, shape, ged_scale)
        if t + 1 == n:
            continue
        f[t + 1], m, v, step = adam_step(
            y[t],
            f[t],
            m,
            v,
            step,
            omega,
            gamma,
            beta,
            delta,
            positive_delta,
            jump_kappa,
            jump_threshold,
            beta1,
            beta2,
            eps,
            clip_grad,
            distribution_code,
            shape,
            ged_scale,
            clip_mode_code,
            asymmetry_enabled,
        )
    return f, loglik, m, v, step


@njit(cache=True)
def adam_forecast(
    previous_return,
    returns,
    last_f,
    last_m,
    last_v,
    last_step,
    omega,
    gamma,
    beta,
    delta,
    positive_delta,
    jump_kappa,
    jump_threshold,
    beta1,
    beta2,
    eps,
    clip_grad,
    distribution_code,
    shape,
    ged_scale,
    clip_mode_code,
    asymmetry_enabled,
):
    """Prediction path exp(f); preserves all four carried states.

    Returns (variance_path, f_path, final_m, final_v, final_step). The final
    moments exclude the last future return, which must be supplied as
    previous_return for a subsequent continuation call.
    """
    n = len(returns)
    h = np.empty(n, dtype=np.float64)
    f = np.empty(n, dtype=np.float64)
    current_f = last_f
    m = last_m
    v = last_v
    step = last_step
    previous = previous_return
    for j in range(n):
        current_f, m, v, step = adam_step(
            previous,
            current_f,
            m,
            v,
            step,
            omega,
            gamma,
            beta,
            delta,
            positive_delta,
            jump_kappa,
            jump_threshold,
            beta1,
            beta2,
            eps,
            clip_grad,
            distribution_code,
            shape,
            ged_scale,
            clip_mode_code,
            asymmetry_enabled,
        )
        f[j] = current_f
        h[j] = math.exp(current_f)
        previous = returns[j]
    return h, f, m, v, step


@njit(cache=True)
def conventional_step(previous, f_previous, p, kind_code, dist_code, shape, lam, expected_abs):
    """Same four benchmark recursions; GAS uses density-consistent score."""
    h_state = math.exp(bounded_f(f_previous))
    h = h_state + DENSITY_EPS
    if kind_code == 0:
        updated = max(p[0] + p[1] * previous * previous + p[2] * h_state, 1e-8)
        return bounded_f(math.log(updated))
    if kind_code == 1:
        updated = max(
            p[0]
            + p[1] * previous * previous
            + p[2] * h_state
            + p[3] * previous * previous * (previous < 0.0),
            1e-8,
        )
        return bounded_f(math.log(updated))
    if kind_code == 2:
        z = previous / math.sqrt(h)
        return bounded_f(p[0] + p[3] * f_previous + p[1] * (abs(z) - expected_abs) + p[2] * z)
    return bounded_f(
        p[0] + p[2] * f_previous + p[1] * density_score(previous, f_previous, dist_code, shape, lam)
    )


@njit(cache=True)
def conventional_filter_nll(y, p, kind_code, dist_code, shape, lam, expected_abs):
    """Drop-in old conventional-kernel signature and (f_path, NLL)."""
    n = len(y)
    if n == 0:
        raise ValueError("The observed sequence is empty")
    f = np.empty(n, dtype=np.float64)
    if kind_code < 2:
        denominator = 1.0 - p[1] - p[2]
        if kind_code == 1:
            denominator -= 0.5 * p[3]
        initial = max(p[0] / max(denominator, 1e-5), 1e-8)
        f[0] = math.log(initial)
    else:
        beta = p[3] if kind_code == 2 else p[2]
        f[0] = bounded_f(p[0] / max(1.0 - beta, 1e-5))
    nll = 0.0
    for j in range(n):
        nll -= density_logpdf(y[j], f[j], dist_code, shape, lam)
        if j + 1 < n:
            f[j + 1] = conventional_step(
                y[j], f[j], p, kind_code, dist_code, shape, lam, expected_abs
            )
    return f, nll


@njit(cache=True)
def conventional_forecast(
    previous_return, returns, last_f, p, kind_code, dist_code, shape, lam, expected_abs
):
    n = len(returns)
    h = np.empty(n, dtype=np.float64)
    f = np.empty(n, dtype=np.float64)
    current_f = last_f
    previous = previous_return
    for j in range(n):
        current_f = conventional_step(
            previous, current_f, p, kind_code, dist_code, shape, lam, expected_abs
        )
        f[j] = current_f
        h[j] = math.exp(current_f)
        previous = returns[j]
    return h, f


def distribution_constants(distribution, shape):
    """Validate effective distribution parameters without silently clipping."""
    code = {"normal": 0, "t": 1, "ged": 2}[distribution]
    effective_shape = float(shape)
    if code == 0:
        if effective_shape != 0.0:
            raise ValueError("Normal shape must be 0")
    elif code == 1:
        if not 2.01 <= effective_shape <= 1000.0:
            raise ValueError("Student-t shape outside [2.01,1000]")
    elif not 0.6 <= effective_shape <= 20.0:
        raise ValueError("GED shape outside [.6,20]")
    lam = float(ged_lambda(effective_shape)) if code == 2 else 1.0
    return (
        code,
        effective_shape,
        lam,
        float(expected_absolute_innovation(code, effective_shape, lam)),
    )


def score(y, f, distribution, shape):
    code, sh, lam, _ = distribution_constants(distribution, shape)
    return float(density_score(float(y), float(f), code, sh, lam))


def logpdf(y, f, distribution, shape):
    code, sh, lam, _ = distribution_constants(distribution, shape)
    return float(density_logpdf(float(y), float(f), code, sh, lam))


def e_abs(distribution, shape):
    """Compatibility name for benchmark's expected absolute innovation."""
    return distribution_constants(distribution, shape)[3]
