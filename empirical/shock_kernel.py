import numpy as np
from numba import njit
from . import kernel as K


@njit(cache=True)
def shock_filter(y, p, b1, b2, cap, dc, sh, lam):
    n = len(y)
    f = np.empty(n)
    f[0] = K.bounded_f(p[0] / (1 - p[2]))
    m = 0.0
    v = 0.0
    step = 0
    ll = 0.0
    for i in range(n):
        ll += K.density_logpdf(y[i], f[i], dc, sh, lam)
        if i == n - 1:
            continue
        z = abs(y[i]) / (np.sqrt(np.exp(f[i])) + 1e-8)
        limit = cap * 5 if z > 4 else cap
        f[i + 1], m, v, step = K.adam_step(
            y[i],
            f[i],
            m,
            v,
            step,
            p[0],
            p[1],
            p[2],
            p[3],
            0.0,
            0.0,
            2.0,
            b1,
            b2,
            1e-8,
            limit,
            dc,
            sh,
            lam,
            0,
            True,
        )
    return f, -ll
