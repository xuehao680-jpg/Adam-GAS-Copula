"""Small per-stream caches; callers reuse standardized scenarios explicitly.

Construct a new object for each N/seed. No global cache, weights or costs.
"""

from collections import OrderedDict
import math
import numpy as np
from scipy.stats import norm, t
from .portfolio_core import uniform_pairs, margin_inverse


class ScenarioCache:
    def __init__(self, n=4096, seed=20260808, capacity=8):
        if not isinstance(capacity, int) or not 1 <= capacity <= 32:
            raise ValueError("capacity must be 1..32")
        self.n = n
        self.seed = seed
        self.capacity = capacity
        self.base = uniform_pairs(n, seed)
        self.base.setflags(write=False)
        self._cache = OrderedDict()

    def _get(self, key, calculate):
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        value = np.asarray(calculate(), float)
        value.setflags(write=False)
        self._cache[key] = value
        while len(self._cache) > self.capacity:
            self._cache.popitem(last=False)
        return value

    def standardized(self, family, dependence, df, margins, *, static=False):
        if len(margins) != 2:
            raise ValueError("two margins required")
        margins = tuple((str(d), float(s)) for d, s in margins)
        rho = float(dependence)
        df = float(df)
        if not np.isfinite(rho):
            raise ValueError("nonfinite dependence")
        if family == "clayton":
            if rho <= 0:
                raise ValueError("theta must be positive")
        elif family in ("gaussian", "student_t"):
            if abs(rho) >= 1:
                raise ValueError("rho must lie in (-1,1)")
        else:
            raise ValueError("unknown family")
        if family == "student_t" and (not np.isfinite(df) or df <= 2):
            raise ValueError("invalid df")
        key = ("static", family, rho, df, margins)
        if static and key in self._cache:
            return self._get(key, lambda: None)
        u, p = self.base.T
        z1 = self._get(("margin1", margins[0]), lambda: margin_inverse(u, *margins[0]))
        if family == "gaussian":
            a = self._get(("normal_u",), lambda: norm.ppf(u))
            b = self._get(("normal_p",), lambda: norm.ppf(p))
            v = norm.cdf(rho * a + math.sqrt(1 - rho * rho) * b)
        elif family == "student_t":
            a = self._get(("t_u", df), lambda: t.ppf(u, df))
            b = self._get(("t_p", df + 1), lambda: t.ppf(p, df + 1))
            v = t.cdf(rho * a + np.sqrt((df + a * a) * (1 - rho * rho) / (df + 1)) * b, df)
        else:
            v = u * np.exp(
                -np.log(np.expm1(-rho / (1 + rho) * np.log(p)) + np.exp(rho * np.log(u))) / rho
            )
        if not np.isfinite(v).all() or ((v <= 0) | (v >= 1)).any():
            raise FloatingPointError("conditional PIT reached numerical boundary")
        z = np.column_stack([z1, margin_inverse(v, *margins[1])])
        z.setflags(write=False)
        return self._get(key, lambda: z) if static else z
