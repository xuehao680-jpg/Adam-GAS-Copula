"""Uniform calibration-only six-call producer for local-calendar comparison.

Prepared API only: no entry point or numerical work on import.  New fits use
three frozen starts and one scaled mean-NLL SLSQP -> L-BFGS-B chain per start.
All physical acceptance conditions use the ORIGINAL TOTAL calibration NLL.
Old sources/results are not written.  Caller guards enforce the new common
absolute deadline, STOP, disk space and local output/cache constraints.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

from .common import check_stop, Stopped

MODELS = ("gas_adam_relax", "gas_adam_downside_relax")
STEPS = (3e-6, 1e-6, 5e-7, 3e-7)
PHYSICAL_BOUNDS = ((-10.0, 10.0), (-0.995, 0.995), (1e-8, 5.0))
KKT_TOLERANCE = 0.001
STATE_MARGIN = 0.001
REPLAY_TOLERANCE = 1e-9


def _guard(guard):
    if not callable(guard):
        raise TypeError("A common absolute-budget/STOP guard is required")
    guard()


def _libraries(guard):
    _guard(guard)
    from . import sensitivity

    sensitivity._load(guard)
    from . import copula_extension as ext

    ext._load_math(guard)
    if tuple(ext.BOUNDS) != PHYSICAL_BOUNDS or ext.KKT_TOLERANCE != KKT_TOLERANCE:
        raise RuntimeError("Frozen physical bounds/KKT tolerance differ")
    if ext.STATE_PATH_MARGIN != STATE_MARGIN or ext.REPLAY_TOLERANCE != REPLAY_TOLERANCE:
        raise RuntimeError("Frozen state/replay acceptance conditions differ")
    return sensitivity.np, ext, sensitivity


def _bounds(model):
    if model not in MODELS:
        raise ValueError("Unsupported remaining122 model")
    return PHYSICAL_BOUNDS + ((0.0, 5.0),) if model == MODELS[1] else PHYSICAL_BOUNDS


def _initial_starts(case, model, ext):
    """Use an accepted same-key warm start, or the original first fixed start.

    An old rejected Adam is still a new candidate, with all three original
    fixed starts. No validation/test results select or modify any start.
    """
    bounds = _bounds(model)
    old = case["old_adam"]
    first = (
        tuple(float(value) for value in old["copula_parameters"])
        if old["valid"] is True
        else tuple(ext.STARTS[0])
    )
    if len(first) != 3:
        raise ValueError("Frozen old Adam warm start must have three parameters")
    starts = (first, tuple(ext.STARTS[1]), tuple(ext.STARTS[2]))
    if model == MODELS[1]:
        starts = tuple(
            start + (delta,) for start, delta in zip(starts, (0.0, 0.05, 0.1), strict=True)
        )
    if any(
        len(start) != len(bounds)
        or any(
            not math.isfinite(value) or not lo <= value <= hi
            for value, (lo, hi) in zip(start, bounds, strict=True)
        )
        for start in starts
    ):
        raise ValueError("Frozen fixed start lies outside unchanged physical bounds")
    return starts


def _validate_prefix(case, model, prepared, z, np):
    """Reject a wrong family or any validation/test extension of the prefix."""
    _bounds(model)
    family = case["family_class"]
    expected_family_id = {"gaussian": 0, "student_t": 1, "clayton": 2}[family]
    if prepared[0] != expected_family_id:
        raise ValueError("Prepared family differs from frozen case identity")
    if family == "student_t" and float(prepared[1]) != float(case["df"]):
        raise ValueError("Prepared Student-t degrees of freedom differ from frozen case")
    residuals = np.ascontiguousarray(z, dtype=float)
    expected_rows = int(case["calibration_rows"])
    if expected_rows < 30 or len(residuals) != expected_rows:
        raise ValueError("Calibration-only prefix length differs from frozen same-key calibration")
    if residuals.ndim != 2 or residuals.shape[1] != 2 or not np.isfinite(residuals).all():
        raise ValueError("Finite calibration-only two-column residual prefix required")
    if prepared[2].shape != residuals.shape:
        raise ValueError("Prepared calibration PIT/residual prefixes differ")
    return residuals


def _stencil(value, lo, hi, h):
    if value - 2 * h >= lo and value + 2 * h <= hi:
        return (-2, -1, 0, 1, 2), (1 / 12, -8 / 12, 0.0, 8 / 12, -1 / 12), "centered"
    if value + 4 * h <= hi:
        return (0, 1, 2, 3, 4), (-25 / 12, 48 / 12, -36 / 12, 16 / 12, -3 / 12), "forward"
    if value - 4 * h >= lo:
        return (0, -1, -2, -3, -4), (25 / 12, -48 / 12, 36 / 12, -16 / 12, 3 / 12), "backward"
    raise ValueError("No feasible prespecified five-point physical stencil")


def _activity(path, np):
    raw, caps = path.scores, path.score_caps
    flags = np.where(raw > caps, 1, np.where(raw < -caps, -1, 0))
    near = bool(
        np.any(np.abs(np.abs(raw) - caps) <= 64 * np.finfo(float).eps * np.maximum(1.0, caps))
    )
    return flags, near


def _projected_interval(x, lower, upper, bounds):
    left, right = [], []
    for value, lo, hi, (bound_lo, bound_hi) in zip(x, lower, upper, bounds, strict=True):
        if value <= bound_lo + 1e-7:
            lo, hi = min(lo, 0.0), min(hi, 0.0)
        elif value >= bound_hi - 1e-7:
            lo, hi = max(lo, 0.0), max(hi, 0.0)
        left.append(float(lo))
        right.append(float(hi))
    return left, right


def local_check(prepared, z, x, model, guard, *, np=None, ext=None, base=None):
    """Fixed four-scale total-NLL FD audit; no step selection or optimization."""
    _guard(guard)
    if np is None or ext is None:
        np, ext, _ = _libraries(guard)
    bounds = _bounds(model)
    vector = np.asarray(x, dtype=float)
    if base is None:
        base = ext.replay(prepared, model, vector, z, budget_guard=guard)
    flags, near = _activity(base, np)
    reasons = ["BASELINE_NEAR_CLIP_KINK"] if near else []
    changes, invalid, scales = [], [], []
    base_ld = base.log_densities.astype(np.longdouble)
    cache = {tuple(map(float, vector)): (base, None)}

    def fixed_replay(a):
        _guard(guard)
        key = tuple(map(float, a))
        if key not in cache:
            try:
                cache[key] = (ext.replay(prepared, model, a, z, budget_guard=guard), None)
            except (ValueError, FloatingPointError, OverflowError) as exc:
                cache[key] = (None, f"{type(exc).__name__}: {exc}")
        return cache[key]

    for relative in STEPS:
        _guard(guard)
        scale = dict(
            relative_h=relative, coordinates=[], gradient=[], roundoff_allowance=[], valid=True
        )
        for i, (lo, hi) in enumerate(bounds):
            h = relative * max(1.0, abs(vector[i]))
            offsets, weights, kind = _stencil(vector[i], lo, hi, h)
            difference = np.zeros(len(z), dtype=np.longdouble)
            rounding = np.longdouble(0)
            coordinate_valid = True
            coordinate = dict(
                index=i,
                physical_h=h,
                stencil=kind,
                offsets=list(offsets),
                coefficients=list(weights),
                perturbations=[],
            )
            for offset, weight in zip(offsets, weights, strict=True):
                point = vector.copy()
                point[i] += offset * h
                if not lo <= point[i] <= hi:
                    raise RuntimeError("Prespecified physical FD stencil left bounds")
                path, error = fixed_replay(point)
                label = dict(
                    relative_h=relative,
                    coordinate=i,
                    offset=offset,
                    physical_coordinate=float(point[i]),
                )
                if path is None:
                    invalid.append(dict(**label, error=error))
                    coordinate["perturbations"].append(dict(**label, valid=False, error=error))
                    coordinate_valid = False
                    continue
                activity, close = _activity(path, np)
                changed = int(np.count_nonzero(activity != flags))
                if close or changed:
                    changes.append(dict(**label, near_clip_kink=close, changed_dates=changed))
                margin = float(
                    np.min(
                        np.minimum(
                            path.states[:, 0] - ext.STATE_MIN, ext.STATE_MAX - path.states[:, 0]
                        )
                    )
                )
                if margin <= 0:
                    invalid.append(dict(**label, error="STATE_DOMAIN_BOUNDARY"))
                    coordinate_valid = False
                density = path.log_densities.astype(np.longdouble)
                difference -= np.longdouble(weight) * (density - base_ld)
                rounding += abs(np.longdouble(weight)) * np.sum(
                    np.abs(density) + np.abs(base_ld), dtype=np.longdouble
                )
                coordinate["perturbations"].append(
                    dict(
                        **label,
                        valid=True,
                        clip_activity_changed=changed,
                        near_clip_kink=close,
                        state_margin=margin,
                    )
                )
            if coordinate_valid:
                gradient = float(np.sum(difference, dtype=np.longdouble) / np.longdouble(h))
                allowance = float(64 * np.finfo(float).eps * rounding / np.longdouble(h))
                if not math.isfinite(gradient) or not math.isfinite(allowance):
                    coordinate_valid = False
                    invalid.append(
                        dict(relative_h=relative, coordinate=i, error="NONFINITE_FD_OR_ALLOWANCE")
                    )
                else:
                    coordinate.update(gradient=gradient, roundoff_allowance=allowance)
                    scale["gradient"].append(gradient)
                    scale["roundoff_allowance"].append(allowance)
            if not coordinate_valid:
                scale["valid"] = False
            scale["coordinates"].append(coordinate)
        scales.append(scale)
    result = dict(
        scales=scales,
        relative_steps=list(STEPS),
        baseline_clip_near_kink=near,
        score_clip_activity_changes=changes,
        invalid_perturbations=invalid,
        reasons=reasons,
        passed=False,
        evaluated_unique_fixed_vectors=len(cache),
        longdouble_mantissa_bits=int(np.finfo(np.longdouble).nmant),
        empirical_error_is_not_a_certified_bound=True,
    )
    if invalid or not all(scale["valid"] for scale in scales):
        reasons.append("INVALID_LOCAL_PERTURBATION")
        return result
    if changes:
        reasons.append("LOCAL_SCORE_CLIP_ACTIVITY_CHANGED")
    gradients = np.asarray([scale["gradient"] for scale in scales[-3:]])
    span = np.max(gradients, axis=0) - np.min(gradients, axis=0)
    error = 4 * span + np.max(
        np.asarray([scale["roundoff_allowance"] for scale in scales[-3:]]), axis=0
    )
    finest = gradients[-1]
    stable = span <= 1e-4 + 0.01 * np.abs(finest)
    lower, upper = _projected_interval(vector, finest - error, finest + error, bounds)
    envelope = float(max(max(abs(lo), abs(hi)) for lo, hi in zip(lower, upper, strict=True)))
    result.update(
        finest_gradient=finest.tolist(),
        empirical_coordinate_error=error.tolist(),
        empirical_projected_interval_lower=lower,
        empirical_projected_interval_upper=upper,
        empirical_kkt_envelope=envelope,
        coordinate_stability=stable.tolist(),
        last_three_scale_span=span.tolist(),
        finest_relative_h=STEPS[-1],
    )
    if not bool(np.all(stable)):
        reasons.append("LOCAL_SCALES_UNSTABLE")
    if envelope > KKT_TOLERANCE:
        reasons.append("LOCAL_PRECISION_ENVELOPE_ABOVE_TOLERANCE")
    result["passed"] = not reasons
    return result


def _check_endpoint(trial, prepared, z, model, guard, np, ext, sensitivity):
    """Uniform same endpoint check, including optimizer success and replay."""
    _guard(guard)
    row = dict(trial)
    row.update(valid=False, reasons=[])
    params = row.get("parameters")
    bounds = _bounds(model)
    if (
        params is None
        or len(params) != len(bounds)
        or not all(math.isfinite(float(v)) for v in params)
    ):
        row["reasons"] = ["NO_FINITE_ENDPOINT"]
        return row
    vector = np.asarray(params, dtype=float)
    if not all(lo <= value <= hi for value, (lo, hi) in zip(vector, bounds, strict=True)):
        row["reasons"] = ["OUTSIDE_PHYSICAL_BOUNDS"]
        return row
    try:
        value, gradient = sensitivity.value_and_grad(prepared, z, vector, model, guard)
        path = ext.replay(prepared, model, vector, z, budget_guard=guard)
    except (ValueError, FloatingPointError, OverflowError) as exc:
        row["reasons"] = [f"{type(exc).__name__}: {exc}"]
        return row
    margin = float(
        np.min(np.minimum(path.states[:, 0] - ext.STATE_MIN, ext.STATE_MAX - path.states[:, 0]))
    )
    projected = ext._projected(vector, gradient, bounds)
    kkt = float(np.max(np.abs(projected)))
    local = local_check(prepared, z, vector, model, guard, np=np, ext=ext, base=path)
    reasons = list(local["reasons"])
    reported = row.get("reported_nll")
    if row.get("optimizer_success") is not True:
        reasons.append("OPTIMIZER_NOT_SUCCESSFUL")
    if not math.isfinite(value) or value >= ext.SENTINEL or not np.isfinite(gradient).all():
        reasons.append("NONFINITE_OR_SENTINEL")
    if margin < STATE_MARGIN:
        reasons.append("STATE_MARGIN_FAILURE")
    if abs(value - path.negative_log_likelihood) > REPLAY_TOLERANCE * (1 + abs(value)):
        reasons.append("TANGENT_REPLAY_MISMATCH")
    if reported is None or not math.isfinite(float(reported)):
        reasons.append("MISSING_FINITE_OPTIMIZER_OBJECTIVE")
    elif abs(float(reported) - value) > REPLAY_TOLERANCE * (1 + abs(value)):
        reasons.append("OPTIMIZER_REPLAY_MISMATCH")
    if kkt > KKT_TOLERANCE:
        reasons.append("ANALYTIC_KKT_ABOVE_TOLERANCE")
    if "finest_gradient" in local:
        if not bool(
            np.all(
                np.abs(gradient - np.asarray(local["finest_gradient"]))
                <= np.asarray(local["empirical_coordinate_error"]) + 1e-7
            )
        ):
            reasons.append("ANALYTIC_LOCAL_FD_DISAGREEMENT")
    else:
        reasons.append("LOCAL_FD_UNAVAILABLE")
    row.update(
        calibration_nll=float(value),
        analytic_gradient=gradient.tolist(),
        analytic_projected_gradient=projected.tolist(),
        analytic_projected_kkt=kkt,
        local_precision=local,
        state_boundary_distance=margin,
        tangent_replay_error=float(abs(value - path.negative_log_likelihood)),
        optimizer_replay_error=None if reported is None else float(abs(float(reported) - value)),
        valid=not reasons,
        reasons=list(dict.fromkeys(reasons)),
    )
    return row


def _candidate(case, model, trials, calls, starts, *, existing=False):
    eligible = [trial for trial in trials if trial["valid"]]
    best = (
        min(eligible, key=lambda trial: (trial["calibration_nll"], trial["trial_id"]))
        if eligible
        else None
    )
    return dict(
        status="CANDIDATE_PASS" if best is not None else "MODEL_REJECTED",
        valid=best is not None,
        parameters=None if best is None else best["parameters"],
        best_trial=best,
        trials=trials,
        optimizer_calls_new=calls,
        calibration_nll=None if best is None else best["calibration_nll"],
        analytic_gradient=None if best is None else best["analytic_gradient"],
        analytic_projected_kkt=None if best is None else best["analytic_projected_kkt"],
        local_precision=None if best is None else best["local_precision"],
        initial_starts=[list(start) for start in starts],
        model=model,
        family=case.get("family_class", case.get("family")),
        degrees_of_freedom=case.get("df"),
        calibration_only=True,
        validation_test_numeric_rows_used=0,
        fixed_existing_endpoint_only=existing,
        no_validation_test_or_risk_selection=True,
        selection="Minimum calibration total NLL among all eligible recorded endpoints; trial_id tie-break",
        acceptance="Same total-NLL analytic projected KKT and fixed four-scale empirical projected envelope <=0.001; empirical error is not certified",
    )


def fit_candidate(case, model, prepared, z, guard, on_trial=None):
    """Run all six fixed analytic-Jacobian calibration calls, never a search loop."""
    np, ext, sensitivity = _libraries(guard)
    bounds = _bounds(model)
    starts = _initial_starts(case, model, ext)
    residuals = _validate_prefix(case, model, prepared, z, np)
    from scipy.optimize import minimize

    scales = np.asarray((1.0, 0.1, 0.1, 0.01) if model == MODELS[1] else (1.0, 0.1, 0.1))
    qbounds = tuple(
        (lo / scale, hi / scale) for (lo, hi), scale in zip(bounds, scales, strict=True)
    )
    n = len(residuals)

    def objective(q):
        _guard(guard)
        try:
            value, gradient = sensitivity.value_and_grad(
                prepared, residuals, q * scales, model, guard
            )
        except (ValueError, FloatingPointError, OverflowError):
            return ext.SENTINEL / n, np.zeros(len(bounds))
        return value / n, gradient * scales / n

    trials, calls = [], 0
    for start_id, start in enumerate(starts):
        q = np.asarray(start) / scales
        for solver_id, method in enumerate(("SLSQP", "L-BFGS-B")):
            _guard(guard)
            calls += 1
            stage_start = (q * scales).tolist()
            options = (
                {"maxiter": 2000, "ftol": 1e-15}
                if method == "SLSQP"
                else {"maxiter": 2000, "maxfun": 30000, "maxls": 50, "ftol": 2.3e-16, "gtol": 1e-12}
            )
            try:
                opt = minimize(
                    objective, q, jac=True, method=method, bounds=qbounds, options=options
                )
            except (Stopped, ext.BudgetInterrupted):
                raise
            except Exception:
                # Numeric-domain evaluations are handled explicitly inside
                # objective. Unexpected solver/implementation faults stop the
                # worker and batch for audit; they are not model rejections.
                raise
            else:
                vector = np.asarray(opt.x) * scales
                finite_vector = vector.shape == scales.shape and bool(np.isfinite(vector).all())
                reported = float(opt.fun) * n
                trial = dict(
                    trial_id=2 * start_id + solver_id,
                    start_id=2 * start_id + solver_id,
                    original_start_id=start_id,
                    method=method,
                    origin="uniform_analytic_calibration_fit",
                    start=stage_start,
                    parameters=vector.tolist() if finite_vector else None,
                    optimizer_success=bool(opt.success),
                    optimizer_message=str(opt.message),
                    reported_nll=reported if math.isfinite(reported) else None,
                )
                checked = _check_endpoint(
                    trial, prepared, residuals, model, guard, np, ext, sensitivity
                )
                # SLSQP's finite physical endpoint seeds only its paired LBF call,
                # regardless of gate outcome.  No new start or solver is added.
                if (
                    solver_id == 0
                    and finite_vector
                    and math.isfinite(reported)
                    and reported < ext.SENTINEL
                ):
                    q = np.asarray(opt.x).copy()
            trials.append(checked)
            if on_trial is not None:
                on_trial(checked)
    if calls != 6 or len(trials) != 6:
        raise RuntimeError("Uniform three-start six-call protocol incomplete")
    return _candidate(case, model, trials, calls, starts)


def check_existing(case, model, params, trial, prepared, z, guard):
    """Check the sole supplied saved accepted endpoint under the same gate.

    Returns the fit_candidate result schema with optimizer_calls_new=0 and
    one checked trial.  It does not fit, search other old endpoints, change the
    endpoint or reinterpret a scientific rejection as an implementation retry.
    """
    np, ext, sensitivity = _libraries(guard)
    starts = _initial_starts(case, model, ext)
    residuals = _validate_prefix(case, model, prepared, z, np)
    original = dict(trial)
    tid = original.get("trial_id", original.get("start_id", 0))
    normalized = dict(
        trial_id=int(tid),
        start_id=int(tid),
        origin="unchanged_existing_accepted_fit",
        parameters=[float(value) for value in params],
        optimizer_success=original.get("optimizer_success") is True,
        optimizer_message=original.get("optimizer_message", ""),
        reported_nll=original.get("reported_nll", original.get("objective")),
        original_trial=original,
    )
    checked = _check_endpoint(normalized, prepared, residuals, model, guard, np, ext, sensitivity)
    return _candidate(case, model, [checked], 0, starts, existing=True)
