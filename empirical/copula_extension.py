"""Prepared three-model Copula extension; no work is started on import.

Models: gas (original raw score), gas_adam_relax, gas_adam_downside_relax.
Parameters are (gbar, beta, gamma[, delta]), with omega=(1-beta)*gbar.
Local-market z=(r-mu)/sqrt(h) must come from the SAME saved marginal/date intervals.
At date t, max(abs(z))>4 raises ONLY that date's score cap from 10 to 50.
Both Adam models use this rule; their bounded joint downside is separate.
All date-t observations enter g[t+1], never the date-t predictive state.

Public API:
  prepare(pit_pairs, family, df=8, budget_guard=None)
  replay(prepared, model, parameters, z_pairs, initial_state=None, step0=None,
         force_fixed_clip=False, budget_guard=None)
  replay_reference(...)  # separate Python transition, same density identities
initial_state is (g,m,v,step), or (g,m,v) with explicit step0.
There are no test-period selection, source writes, markers, hashes or runners.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import math
import os
import sys

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
MODELS = ("gas", "gas_adam_relax", "gas_adam_downside_relax")
BASE_CLIP = 10.0
SHOCK_THRESHOLD = 4.0
RELAX_MULTIPLIER = 5.0
DOWNSIDE_CLIP = 10.0
BETA1 = 0.9
BETA2 = 0.999
EPSILON = 1e-8
STATE_MIN = -20.0
STATE_MAX = 20.0
BOUNDS = ((-10.0, 10.0), (-0.995, 0.995), (1e-8, 5.0))
STARTS = ((-0.05, 0.80, 0.05), (0.00, 0.90, 0.10), (0.05, 0.60, 0.20))
DELTA_STARTS = (0.0, 0.05, 0.10)
LBFGS_OPTIONS = {"maxiter": 2000, "maxfun": 20000, "ftol": 1e-12, "gtol": 1e-8}
POWELL_OPTIONS = {"maxiter": 2000, "maxfev": 20000, "xtol": 1e-8, "ftol": 1e-10}
KKT_TOLERANCE = 1e-3
REPLAY_TOLERANCE = 1e-9
STATE_PATH_MARGIN = 1e-3
SENTINEL = 1e100
np = None
_MATH = None
_FAST = None
_DENS_ELL = None
_DENS_CLAY = None


class BudgetInterrupted(RuntimeError):
    """An external guard interrupted work; never convert it into a fit trial."""


def _guard(callback):
    if callback is not None:
        if not callable(callback):
            raise TypeError("budget_guard must be callable")
        try:
            callback()
        except Exception as exc:
            raise BudgetInterrupted(str(exc)) from exc


def _load_math(budget_guard=None):
    """Load the validated density functions and compile the state update."""
    global np, _MATH, _FAST, _DENS_ELL, _DENS_CLAY
    _guard(budget_guard)
    if _MATH is not None:
        return _MATH
    CACHE.mkdir(parents=True, exist_ok=True)
    import numpy as numpy
    from numba import njit, config

    config.CACHE_DIR = str(CACHE)
    from . import density_source as mod

    np = numpy
    _DENS_ELL = mod._elliptical_log_density_score
    _DENS_CLAY = mod._clayton_log_density_score
    _FAST = njit(cache=True, fastmath=False)(_compiled_loop)
    _MATH = mod
    _guard(budget_guard)
    return mod


def _projected(vector, gradient, bounds):
    result = gradient.copy()
    for i, (lower, upper) in enumerate(bounds):
        if vector[i] <= lower + 1e-7:
            result[i] = min(gradient[i], 0.0)
        elif vector[i] >= upper - 1e-7:
            result[i] = max(gradient[i], 0.0)
    return result


def prepare(pit_pairs, family, df=8.0, *, budget_guard=None):
    """Use the unchanged 10/17 PIT validation and SciPy quantile preparation."""
    return _load_math(budget_guard).prepare(pit_pairs, str(family).lower(), float(df))


@dataclass(frozen=True)
class ReplayResult:
    states: object
    dependence_parameters: object
    log_densities: object
    scores: object
    clipped_scores: object
    score_caps: object
    downside_signals: object
    shock_flags: object
    model: str
    family: str

    @property
    def negative_log_likelihood(self):
        return float(-self.log_densities.sum())

    @property
    def terminal_state(self):
        a = self.states[-1]
        return float(a[0]), float(a[1]), float(a[2]), int(a[3])


def _compiled_loop(fid, mid, coords, z, df, gbar, beta, gamma, delta, g, m, second, step, fixed):
    n = len(coords)
    states = np.empty((n + 1, 4))
    dep = np.empty(n)
    lds = np.empty(n)
    scores = np.empty(n)
    clipped = np.empty(n)
    caps = np.empty(n)
    signals = np.empty(n)
    shocks = np.empty(n, dtype=np.bool_)
    states[0, 0] = g
    states[0, 1] = m
    states[0, 2] = second
    states[0, 3] = step
    omega = (1.0 - beta) * gbar
    for i in range(n):
        if fid == 2:
            dep[i] = 1e-4 + math.log1p(math.exp(g))
            ld, q = _DENS_CLAY(coords[i, 0], coords[i, 1], g)
        else:
            dep[i] = 0.995 * math.tanh(g)
            ld, q = _DENS_ELL(coords[i, 0], coords[i, 1], g, -1.0 if fid == 0 else df)
        lds[i] = ld
        scores[i] = q
        shock = max(abs(z[i, 0]), abs(z[i, 1])) > 4.0
        shocks[i] = shock
        signal = min(max(-z[i, 0], 0.0), max(-z[i, 1], 0.0), 10.0) if mid == 2 else 0.0
        signals[i] = signal
        if mid == 0:
            used = q
            cap = 0.0
            innovation = q
            step += 1
        else:
            cap = 10.0 if fixed or not shock else 50.0
            used = max(-cap, min(cap, q))
            step += 1
            m = 0.9 * m + (1.0 - 0.9) * used
            second = 0.999 * second + (1.0 - 0.999) * used * used
            mh = m / (1.0 - 0.9**step)
            vh = second / (1.0 - 0.999**step)
            innovation = mh / (math.sqrt(vh) + 1e-8)
        next_g = omega + beta * g + gamma * innovation + delta * signal
        if not math.isfinite(next_g) or not -20.0 <= next_g <= 20.0:
            raise FloatingPointError("Copula transition left state domain")
        clipped[i] = used
        caps[i] = cap
        g = next_g
        states[i + 1, 0] = g
        states[i + 1, 1] = m
        states[i + 1, 2] = second
        states[i + 1, 3] = step
    return states, dep, lds, scores, clipped, caps, signals, shocks


def _reference_loop(fid, mid, coords, z, df, gbar, beta, gamma, delta, g, m, second, step, fixed):
    """Separate Python transition for prefix, nesting and continuation checks."""
    mod = _MATH
    state_rows = [(g, m, second, step)]
    dep = []
    lds = []
    raw = []
    used_path = []
    caps = []
    signals = []
    shocks = []
    for pair, residual in zip(coords, z, strict=True):
        if fid == 2:
            dependence = 1e-4 + math.log1p(math.exp(g))
            ld, q = mod._clayton_log_density_score.py_func(float(pair[0]), float(pair[1]), g)
        else:
            dependence = 0.995 * math.tanh(g)
            ld, q = mod._elliptical_log_density_score.py_func(
                float(pair[0]), float(pair[1]), g, -1.0 if fid == 0 else df
            )
        shock = bool(max(abs(float(residual[0])), abs(float(residual[1]))) > SHOCK_THRESHOLD)
        signal = (
            min(max(-float(residual[0]), 0.0), max(-float(residual[1]), 0.0), DOWNSIDE_CLIP)
            if mid == 2
            else 0.0
        )
        step += 1
        if mid == 0:
            cap = 0.0
            used = q
            innovation = q
        else:
            cap = BASE_CLIP if fixed or not shock else BASE_CLIP * RELAX_MULTIPLIER
            used = min(max(q, -cap), cap)
            m = BETA1 * m + (1.0 - BETA1) * used
            second = BETA2 * second + (1.0 - BETA2) * used**2
            innovation = (m / (1.0 - BETA1**step)) / (
                math.sqrt(second / (1.0 - BETA2**step)) + EPSILON
            )
        new_g = (1.0 - beta) * gbar + beta * g + gamma * innovation + delta * signal
        if not math.isfinite(new_g) or not STATE_MIN <= new_g <= STATE_MAX:
            raise FloatingPointError("Copula transition left state domain")
        dep.append(dependence)
        lds.append(ld)
        raw.append(q)
        used_path.append(used)
        caps.append(cap)
        signals.append(signal)
        shocks.append(shock)
        g = new_g
        state_rows.append((g, m, second, step))
    return tuple(
        np.asarray(x, dtype=bool if k == 7 else float)
        for k, x in enumerate((state_rows, dep, lds, raw, used_path, caps, signals, shocks))
    )


def replay(
    prepared,
    model,
    parameters,
    z_pairs=None,
    *,
    initial_state=None,
    step0=None,
    force_fixed_clip=False,
    budget_guard=None,
    reference=False,
):
    """Return pre-observation forecasts and n+1 full states; cap=0 means raw GAS."""
    _load_math(budget_guard)
    if model not in MODELS:
        raise ValueError("Unsupported model")
    mid = MODELS.index(model)
    fid, df, coords = prepared
    coords = np.ascontiguousarray(coords, dtype=float)
    if (
        fid not in (0, 1, 2)
        or coords.ndim != 2
        or coords.shape[1] != 2
        or len(coords) == 0
        or not np.isfinite(coords).all()
    ):
        raise ValueError("Invalid prepared coordinates")
    values = np.asarray(parameters, dtype=float)
    if values.shape != ((4,) if mid == 2 else (3,)) or not np.isfinite(values).all():
        raise ValueError("Invalid parameter vector")
    gbar, beta, gamma = map(float, values[:3])
    delta = float(values[3]) if mid == 2 else 0.0
    if (
        not STATE_MIN <= gbar <= STATE_MAX
        or not -0.999 <= beta <= 0.999
        or not 0.0 <= gamma <= 5.0
        or not 0.0 <= delta <= 5.0
    ):
        raise ValueError("Parameters outside replay domain")
    if z_pairs is None:
        if mid != 0:
            raise ValueError("Both Adam models require aligned local residual pairs")
        z = np.zeros_like(coords)
    else:
        z = np.ascontiguousarray(z_pairs, dtype=float)
    if z.shape != coords.shape or not np.isfinite(z).all():
        raise ValueError("Finite aligned local residual pairs required")
    if initial_state is None:
        if step0 not in (None, 0):
            raise ValueError("Nonzero step0 requires a full state")
        state = (gbar, 0.0, 0.0, 0)
    else:
        state = tuple(initial_state)
        if len(state) == 3:
            if step0 is None:
                raise ValueError("Three-value state requires explicit step0")
            state = state + (step0,)
        if len(state) != 4:
            raise ValueError("State must contain g,m,v,step")
        if step0 is not None and step0 != state[3]:
            raise ValueError("State step and step0 disagree")
    g, m, v = map(float, state[:3])
    step = state[3]
    if (
        isinstance(step, bool)
        or int(step) != step
        or step < 0
        or not all(math.isfinite(a) for a in (g, m, v))
        or v < 0
        or not STATE_MIN <= g <= STATE_MAX
    ):
        raise ValueError("Invalid full state")
    function = _reference_loop if reference else _FAST
    arrays = function(
        int(fid),
        mid,
        coords,
        z,
        float(df),
        gbar,
        beta,
        gamma,
        delta,
        g,
        m,
        v,
        int(step),
        bool(force_fixed_clip),
    )
    _guard(budget_guard)
    if not all(np.isfinite(a).all() for a in arrays):
        raise FloatingPointError("Nonfinite replay output")
    family = ("gaussian", "student_t", "clayton")[fid]
    return ReplayResult(*arrays, model=model, family=family)


def replay_reference(*args, **kwargs):
    kwargs["reference"] = True
    return replay(*args, **kwargs)
