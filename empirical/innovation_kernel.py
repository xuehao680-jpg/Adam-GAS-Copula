"""P7: innovation energy about the PREVIOUS bias-corrected first moment."""

import math
import numpy as np
from numba import njit
from . import kernel as K


@njit(cache=True)
def innovation_step(y, f, m, v, step, p, b1, b2, cap, dc, shape, lam, kappa):
    ft = K.bounded_f(f)
    raw = K.density_score(y, ft, dc, shape, lam)
    g = min(max(raw, -cap), cap)
    previous_mhat = m / (1.0 - b1**step) if step else 0.0
    innovation = g - previous_mhat
    energy = (1.0 - kappa) * g * g + kappa * innovation * innovation
    next_step = step + 1
    next_m = b1 * m + (1.0 - b1) * g
    # Preserve the original multiplication order at the exact kappa=0 limit.
    next_v = b2 * v + (1.0 - b2) * g * g if kappa == 0.0 else b2 * v + (1.0 - b2) * energy
    mh = next_m / (1.0 - b1**next_step)
    vh = next_v / (1.0 - b2**next_step)
    next_f = p[0] + p[2] * ft + p[1] * mh / (math.sqrt(vh) + 1e-8) + 0.0 + 0.0 + 0.0
    return K.bounded_f(next_f), next_m, next_v, next_step


@njit(cache=True)
def innovation_filter(y, p, b1, b2, cap, dc, shape, lam, kappa):
    if len(y) == 0:
        raise ValueError("Empty filter input")
    f = np.empty(len(y))
    f[0] = K.bounded_f(p[0] / (1.0 - p[2]))
    m = v = ll = 0.0
    step = 0
    for i in range(len(y)):
        ll += K.density_logpdf(y[i], f[i], dc, shape, lam)
        if i + 1 < len(y):
            f[i + 1], m, v, step = innovation_step(
                y[i], f[i], m, v, step, p, b1, b2, cap, dc, shape, lam, kappa
            )
    return f, -ll, m, v, step


@njit(cache=True)
def innovation_forecast(
    previous_return, returns, f, m, v, step, p, b1, b2, cap, dc, shape, lam, kappa
):
    h = np.empty(len(returns))
    path = np.empty(len(returns))
    previous = previous_return
    for i in range(len(returns)):
        f, m, v, step = innovation_step(
            previous, f, m, v, step, p, b1, b2, cap, dc, shape, lam, kappa
        )
        path[i] = f
        h[i] = math.exp(f)
        previous = returns[i]
    return h, path, m, v, step


@njit(cache=True)
def innovation_trace(y, p, b1, b2, cap, dc, shape, lam, kappa):
    z = np.empty((len(y), 10))
    f = K.bounded_f(p[0] / (1.0 - p[2]))
    m = v = 0.0
    step = 0
    for i in range(len(y)):
        raw = K.density_score(y[i], f, dc, shape, lam)
        g = min(max(raw, -cap), cap)
        old_mhat = m / (1.0 - b1**step) if step else 0.0
        innovation = g - old_mhat
        energy = (1.0 - kappa) * g * g + kappa * innovation * innovation
        z[i, 0] = f
        nf, m, v, step = innovation_step(y[i], f, m, v, step, p, b1, b2, cap, dc, shape, lam, kappa)
        mh = m / (1.0 - b1**step)
        vh = v / (1.0 - b2**step)
        z[i, 1] = raw
        z[i, 2] = g
        z[i, 3] = mh
        z[i, 4] = vh
        z[i, 5] = p[1] * mh / (math.sqrt(vh) + 1e-8)
        z[i, 6] = step
        z[i, 7] = old_mhat
        z[i, 8] = innovation
        z[i, 9] = energy
        f = nf
    return z
