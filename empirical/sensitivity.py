"""Same-model forward sensitivities for the authorized local-calendar cells.

Families: Gaussian, Student-t(df=4,6,8,12,20,30), Clayton.  Models:
gas_adam_relax (three physical parameters) and gas_adam_downside_relax (four).
No fit, data loading, endpoint selection, QMC, result writes or entry point.
Importing does not load numerical libraries, compile Numba or replay a path.

Every numerical API requires the caller's absolute-budget/STOP guard.  Every
temporary and compilation cache is put beneath this local cache root.  Prior
sources, budgets and successful/rejected result versions are read-only.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import site
import sys

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
MODELS = ("gas_adam_relax", "gas_adam_downside_relax")
STUDENT_T_DFS = (4.0, 6.0, 8.0, 12.0, 20.0, 30.0)
BASE_BOUNDS = ((-10.0, 10.0), (-0.995, 0.995), (1e-8, 5.0))
STATE_MIN, STATE_MAX = -20.0, 20.0
PARAMETER_NAMES = ("gbar", "beta", "gamma", "delta")
np = None
_ELLIPTICAL = None
_CLAYTON = None
_FAST = None


class NonDifferentiablePoint(ValueError):
    """Actual raw score is numerically indistinguishable from a clip kink."""


def _guard(guard):
    if not callable(guard):
        raise TypeError("A caller absolute-budget/STOP guard callback is required")
    guard()


def _load(guard):
    global np, _ELLIPTICAL, _CLAYTON, _FAST
    _guard(guard)
    if _FAST is not None:
        return
    CACHE.mkdir(exist_ok=True)
    import numpy as numpy
    from numba import njit, config

    config.CACHE_DIR = str(CACHE)
    if config.CACHE_DIR != str(CACHE):
        raise RuntimeError("Sensitivity compilation cache must stay in cache root")
    np = numpy
    _ELLIPTICAL = njit(cache=True, fastmath=False)(_elliptical_math)
    _CLAYTON = njit(cache=True, fastmath=False)(_clayton_math)
    _FAST = njit(cache=True, fastmath=False)(_sensitivity_loop)
    _guard(guard)


def _elliptical_math(x, y, state, nu):
    """Original density/score operation order, then analytic d(score)/dg.

    nu<0 gives Gaussian; positive nu is the unchanged ordinary-t coordinate
    Copula.  Prepared Student-t coordinates come from the original prepare.
    """
    rho = 0.995 * math.tanh(state)
    drho = 0.995 * (1.0 - math.tanh(state) ** 2)
    denominator = 1.0 - rho * rho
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
    # For Q=N/D: Q''=2N/D²+4rho Q'/D, since (N'D+2rho N)'=2N.
    second_quadratic = (
        2.0 * numerator / (denominator * denominator) + 4.0 * rho * d_quadratic / denominator
    )
    base_second = (1.0 + rho * rho) / (denominator * denominator)
    if nu < 0.0:
        second_rho = base_second - 0.5 * second_quadratic
    else:
        nu_plus_q = nu + quadratic
        second_rho = base_second - 0.5 * (nu + 2.0) * (
            second_quadratic / nu_plus_q - d_quadratic * d_quadratic / (nu_plus_q * nu_plus_q)
        )
    second_link = -2.0 * math.tanh(state) * drho
    score_derivative = second_rho * drho * drho + derivative_rho * second_link
    if (
        not math.isfinite(log_density)
        or not math.isfinite(score)
        or not math.isfinite(score_derivative)
    ):
        raise FloatingPointError("Elliptical sensitivity density is nonfinite")
    return log_density, score, score_derivative


def _clayton_math(u, v, state):
    """Original softplus-theta density/score plus analytic second derivative."""
    if state > 0.0:
        soft = state + math.log1p(math.exp(-state))
    else:
        soft = math.log1p(math.exp(state))
    theta = 1e-4 + soft
    dtheta = 1.0 / (1.0 + math.exp(-state))
    log_u, log_v = math.log(u), math.log(v)
    u_power, v_power = math.exp(-theta * log_u), math.exp(-theta * log_v)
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
    second_aggregate = log_u * log_u * u_power + log_v * log_v * v_power
    d_log_aggregate = d_aggregate / aggregate
    second_log_aggregate = second_aggregate / aggregate - d_log_aggregate * d_log_aggregate
    second_theta = (
        -1.0 / ((1.0 + theta) * (1.0 + theta))
        + 2.0 * d_log_aggregate / (theta * theta)
        - (2.0 + 1.0 / theta) * second_log_aggregate
        - 2.0 * log_aggregate / (theta * theta * theta)
    )
    score_derivative = second_theta * dtheta * dtheta + derivative_theta * dtheta * (1.0 - dtheta)
    if (
        not math.isfinite(log_density)
        or not math.isfinite(score)
        or not math.isfinite(score_derivative)
    ):
        raise FloatingPointError("Clayton sensitivity density is nonfinite")
    return log_density, score, score_derivative


def _sensitivity_loop(fid, mid, coords, z, df, x):
    """Full unchanged Adam path and physical parameter forward Jacobians."""
    n, p = len(coords), len(x)
    gbar, beta, gamma = x[0], x[1], x[2]
    delta = x[3] if mid == 1 else 0.0
    g, moment, second, step = gbar, 0.0, 0.0, 0
    omega = (1.0 - beta) * gbar
    dg = np.zeros(p)
    dg[0] = 1.0
    dm, dv = np.zeros(p), np.zeros(p)
    states = np.empty((n + 1, 4))
    sensitivities = np.empty((n + 1, 3, p))
    dep, lds, scores, score_derivatives = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    used_path, caps, signals = np.empty(n), np.empty(n), np.empty(n)
    shocks, clip_distances = np.empty(n, dtype=np.bool_), np.empty(n)
    gradient_path = np.empty((n, p))
    gradient, compensation = np.zeros(p), np.zeros(p)
    states[0, 0], states[0, 1], states[0, 2], states[0, 3] = g, moment, second, step
    for j in range(p):
        sensitivities[0, 0, j] = dg[j]
        sensitivities[0, 1, j] = dm[j]
        sensitivities[0, 2, j] = dv[j]
    for i in range(n):
        if fid == 2:
            ld, q, qg = _CLAYTON(coords[i, 0], coords[i, 1], g)
            dep[i] = 1e-4 + math.log1p(math.exp(g))
        else:
            ld, q, qg = _ELLIPTICAL(coords[i, 0], coords[i, 1], g, -1.0 if fid == 0 else df)
            dep[i] = 0.995 * math.tanh(g)
        lds[i], scores[i], score_derivatives[i] = ld, q, qg
        shock = max(abs(z[i, 0]), abs(z[i, 1])) > 4.0
        cap = 50.0 if shock else 10.0
        signal = min(max(-z[i, 0], 0.0), max(-z[i, 1], 0.0), 10.0) if mid == 1 else 0.0
        shocks[i], caps[i], signals[i] = shock, cap, signal
        distance = abs(abs(q) - cap)
        clip_distances[i] = distance
        if distance <= 64.0 * 2.220446049250313e-16 * max(1.0, cap):
            raise ValueError("SCORE_CLIP_KINK")
        active = -cap < q < cap
        used = max(-cap, min(cap, q))
        used_path[i] = used
        # Density t uses g[t], before observation t updates either historical moment.
        for j in range(p):
            term = -q * dg[j]
            gradient_path[i, j] = term
            corrected = term - compensation[j]
            new_total = gradient[j] + corrected
            compensation[j] = (new_total - gradient[j]) - corrected
            gradient[j] = new_total
        step += 1
        for j in range(p):
            derivative_used = qg * dg[j] if active else 0.0
            dm[j] = 0.9 * dm[j] + (1.0 - 0.9) * derivative_used
            dv[j] = 0.999 * dv[j] + (1.0 - 0.999) * 2.0 * used * derivative_used
        moment = 0.9 * moment + (1.0 - 0.9) * used
        second = 0.999 * second + (1.0 - 0.999) * used * used
        bias_m, bias_v = 1.0 - 0.9**step, 1.0 - 0.999**step
        mh, vh = moment / bias_m, second / bias_v
        root_v = math.sqrt(vh)
        denominator = root_v + 1e-8
        innovation = mh / denominator
        next_dg = np.empty(p)
        for j in range(p):
            dmh, dvh = dm[j] / bias_m, dv[j] / bias_v
            if root_v > 0.0:
                droot = dvh / (2.0 * root_v)
                dinnovation = dmh / denominator - innovation * droot / denominator
            else:
                if mh != 0.0 or dvh != 0.0:
                    raise FloatingPointError("Inconsistent zero-second-moment derivative")
                dinnovation = dmh / 1e-8
            derivative = beta * dg[j] + gamma * dinnovation
            if j == 0:
                derivative += 1.0 - beta
            elif j == 1:
                derivative += g - gbar
            elif j == 2:
                derivative += innovation
            else:
                derivative += signal
            next_dg[j] = derivative
        next_g = omega + beta * g + gamma * innovation + delta * signal
        if not math.isfinite(next_g) or not -20.0 <= next_g <= 20.0:
            raise FloatingPointError("Copula transition left state domain")
        g, dg = next_g, next_dg
        states[i + 1, 0], states[i + 1, 1], states[i + 1, 2], states[i + 1, 3] = (
            g,
            moment,
            second,
            step,
        )
        for j in range(p):
            sensitivities[i + 1, 0, j] = dg[j]
            sensitivities[i + 1, 1, j] = dm[j]
            sensitivities[i + 1, 2, j] = dv[j]
    return (
        states,
        dep,
        lds,
        scores,
        used_path,
        caps,
        signals,
        shocks,
        sensitivities,
        gradient_path,
        gradient,
        score_derivatives,
        clip_distances,
    )


def replay_with_gradient(prepared, z, x, model, guard, *, reference=False):
    """Full calibration replay plus exact physical sensitivities.

    prepared is unchanged copula_extension.prepare output (fid,df,coordinates).
    Initial g=gbar,m=v=0,step=0; this API never continues validation/test states.
    The bias counter is an observation count with zero parameter derivatives.
    reference=True evaluates the sensitivity recursion in ordinary Python.
    """
    _load(guard)
    if model not in MODELS:
        raise ValueError("Only the two authorized relaxed Adam models are supported")
    mid = MODELS.index(model)
    fid, df, coordinates = prepared
    if fid not in (0, 1, 2) or not math.isfinite(float(df)):
        raise ValueError("Unsupported prepared Copula family")
    if fid == 1 and float(df) not in STUDENT_T_DFS:
        raise ValueError("Student-t degrees of freedom outside unchanged six-value grid")
    coords = np.ascontiguousarray(coordinates, dtype=float)
    residuals = np.ascontiguousarray(z, dtype=float)
    vector = np.asarray(x, dtype=float)
    bounds = BASE_BOUNDS + ((0.0, 5.0),) if mid == 1 else BASE_BOUNDS
    if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) == 0:
        raise ValueError("Nonempty two-column prepared calibration coordinates required")
    if (
        residuals.shape != coords.shape
        or not np.isfinite(coords).all()
        or not np.isfinite(residuals).all()
    ):
        raise ValueError("Aligned finite fixed calibration residuals required")
    if vector.shape != (len(bounds),) or not np.isfinite(vector).all():
        raise ValueError("Finite model-specific physical parameters required")
    if any(not lo <= value <= hi for value, (lo, hi) in zip(vector, bounds, strict=True)):
        raise ValueError("Unchanged physical parameter bounds violated")
    _guard(guard)
    function = _sensitivity_loop if reference else _FAST
    try:
        arrays = function(int(fid), mid, coords, residuals, float(df), vector)
    except ValueError as exc:
        if "SCORE_CLIP_KINK" in str(exc):
            raise NonDifferentiablePoint(
                "Actual calibration path reaches score clipping kink"
            ) from exc
        raise
    _guard(guard)
    if not all(np.isfinite(array).all() for array in arrays):
        raise FloatingPointError("Nonfinite calibration sensitivity output")
    names = (
        "states",
        "dependence_parameters",
        "log_densities",
        "scores",
        "clipped_scores",
        "score_caps",
        "downside_signals",
        "shock_flags",
        "state_sensitivities",
        "gradient_path",
        "gradient",
        "score_state_derivatives",
        "clip_distances",
    )
    result = dict(zip(names, arrays, strict=True))
    result["negative_log_likelihood"] = float(-result["log_densities"].sum())
    result["state_boundary_distance"] = float(
        np.min(np.minimum(result["states"][:, 0] - STATE_MIN, STATE_MAX - result["states"][:, 0]))
    )
    result["minimum_score_clip_distance"] = float(np.min(result["clip_distances"]))
    result["parameter_names"] = PARAMETER_NAMES[: len(bounds)]
    result["family"] = ("gaussian", "student_t", "clayton")[fid]
    result["degrees_of_freedom"] = float(df)
    result["model"] = model
    result["calibration_rows"] = len(coords)
    return result


def value_and_grad(prepared, z, x, model, guard):
    """Return unchanged total calibration NLL and analytic physical gradient."""
    result = replay_with_gradient(prepared, z, x, model, guard)
    return result["negative_log_likelihood"], result["gradient"].copy()


def compare_original_replay(prepared, z, x, model, guard, *, extension=None):
    """Independent full-path comparison helper, no scientific acceptance flag.

    The preserved extension can be passed explicitly to prevent ambiguous
    module discovery.  Both its compiled and independent Python recurrences
    are compared.  This helper never changes a numerical acceptance tolerance.
    """
    derived = replay_with_gradient(prepared, z, x, model, guard)
    if extension is None:
        from . import copula_extension as extension
    preserved = extension.replay(prepared, model, x, z, budget_guard=guard)
    reference = extension.replay_reference(prepared, model, x, z, budget_guard=guard)
    report = {}
    for name in (
        "states",
        "dependence_parameters",
        "log_densities",
        "scores",
        "clipped_scores",
        "score_caps",
        "downside_signals",
        "shock_flags",
    ):
        current, old, ref = derived[name], getattr(preserved, name), getattr(reference, name)
        report[name] = dict(
            compiled_exact=bool(np.array_equal(current, old)),
            compiled_max_abs=float(np.max(np.abs(current.astype(float) - old.astype(float)))),
            python_reference_max_abs=float(
                np.max(np.abs(current.astype(float) - ref.astype(float)))
            ),
        )
    report["total_nll_difference"] = float(
        derived["negative_log_likelihood"] - preserved.negative_log_likelihood
    )
    report["gradient"] = derived["gradient"].tolist()
    report["state_boundary_distance"] = derived["state_boundary_distance"]
    report["minimum_score_clip_distance"] = derived["minimum_score_clip_distance"]
    report["scientific_acceptance"] = False
    return report
