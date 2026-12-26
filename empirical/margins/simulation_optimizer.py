"""Matched dual-solver optimizer for the frozen GAS benchmark.

Every model and every frozen start receives both L-BFGS-B and Powell. Candidate
acceptance retains the Phase 1 replay, KKT, and state-boundary requirements.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from . import protocol
from .optimizer import (
    CopulaFit,
    FitTrial,
    _finite_difference_gradient,
    _fit_start,
    _objective,
    _projected_gradient,
    _replay,
)


POWELL_OPTIONS = {
    "maxiter": 2000,
    "maxfev": 20000,
    "xtol": 1e-8,
    "ftol": 1e-10,
}


def fit_copula_matched(
    pit_pairs: np.ndarray,
    family: str,
    model: str,
    *,
    degrees_of_freedom: float = 8.0,
    use_numba: bool = False,
) -> CopulaFit:
    """Fit one cell with two solvers for every prespecified start."""

    model = str(model).lower()
    family = str(family).lower()
    if family == "student_t" and degrees_of_freedom not in protocol.STUDENT_T_DF_GRID:
        raise ValueError("Student-t degrees of freedom is outside the frozen grid")
    if model == "static":
        starts = tuple((value,) for value in protocol.STATIC_STARTS)
        bounds = protocol.STATIC_BOUNDS
    elif model in {"gas", "gas_adam"}:
        starts = protocol.DYNAMIC_STARTS
        bounds = protocol.DYNAMIC_BOUNDS
    else:
        raise ValueError("model must be static, gas, or gas_adam")

    pairs = np.asarray(pit_pairs, dtype=float)
    trials = []
    for start_id, start in enumerate(starts):
        trials.append(
            _fit_start(
                pairs,
                family,
                model,
                degrees_of_freedom,
                2 * start_id,
                start,
                bounds,
                use_numba=use_numba,
            )
        )
        trials.append(
            _fit_start_powell(
                pairs,
                family,
                model,
                degrees_of_freedom,
                2 * start_id + 1,
                start,
                bounds,
                use_numba=use_numba,
            )
        )
    accepted = [trial for trial in trials if trial.valid]
    if not accepted:
        flags = ",".join(trial.failure_flag for trial in trials)
        raise RuntimeError(f"all matched Copula trials failed: {flags}")
    best = min(accepted, key=lambda trial: (trial.replay_nll, trial.start_id))
    replay = _replay(
        pairs,
        family,
        model,
        best.fitted,
        degrees_of_freedom,
        use_numba=use_numba,
    )
    return CopulaFit(
        family=family,
        model=model,
        degrees_of_freedom=float(degrees_of_freedom),
        best_trial=best,
        trials=tuple(trials),
        replay=replay,
    )


def _fit_start_powell(
    pairs,
    family,
    model,
    degrees_of_freedom,
    start_id,
    start,
    bounds,
    *,
    use_numba: bool = False,
) -> FitTrial:
    objective = lambda vector: _objective(
        vector,
        pairs,
        family,
        model,
        degrees_of_freedom,
        use_numba=use_numba,
    )
    try:
        result = minimize(
            objective,
            np.asarray(start, dtype=float),
            method="Powell",
            bounds=bounds,
            options=POWELL_OPTIONS,
        )
    except Exception as exc:
        return _failed_trial(
            start_id,
            start,
            f"Powell {type(exc).__name__}: {exc}",
            "SOLVER_EXCEPTION",
        )

    vector = tuple(float(value) for value in result.x)
    replay_nll = float(objective(np.asarray(vector)))
    reported = float(result.fun)
    replay_error = abs(replay_nll - reported)
    gradient = _finite_difference_gradient(objective, np.asarray(vector), bounds)
    projected = _projected_gradient(np.asarray(vector), gradient, bounds)
    kkt = float(np.max(np.abs(projected)))
    try:
        replay = _replay(
            pairs,
            family,
            model,
            vector,
            degrees_of_freedom,
            use_numba=use_numba,
        )
        boundary_distance = float(
            np.min(
                np.minimum(
                    replay.states[:, 0] - protocol.STATE_MIN,
                    protocol.STATE_MAX - replay.states[:, 0],
                )
            )
        )
    except (ValueError, FloatingPointError, OverflowError):
        boundary_distance = 0.0
    finite = all(
        math.isfinite(value) for value in (reported, replay_nll, replay_error, kkt, *vector)
    )
    replay_ok = replay_error <= protocol.REPLAY_TOLERANCE * (1.0 + abs(replay_nll))
    valid = bool(
        result.success
        and finite
        and replay_nll < protocol.OBJECTIVE_SENTINEL
        and replay_ok
        and kkt <= protocol.KKT_TOLERANCE
        and boundary_distance >= protocol.STATE_PATH_MARGIN
    )
    if not result.success:
        flag = "OPTIMIZER_FAILURE"
    elif not finite or replay_nll >= protocol.OBJECTIVE_SENTINEL:
        flag = "NONFINITE_OR_SENTINEL"
    elif not replay_ok:
        flag = "REPLAY_MISMATCH"
    elif kkt > protocol.KKT_TOLERANCE:
        flag = "KKT_FAILURE"
    elif boundary_distance < protocol.STATE_PATH_MARGIN:
        flag = "STATE_BOUNDARY_FAILURE"
    else:
        flag = "OK"
    return FitTrial(
        start_id=int(start_id),
        start=tuple(float(value) for value in start),
        fitted=vector if finite else None,
        optimizer_success=bool(result.success),
        optimizer_message=f"Powell: {result.message}",
        objective=reported,
        replay_nll=replay_nll,
        replay_error=replay_error,
        projected_gradient_norm=kkt,
        state_boundary_distance=boundary_distance,
        valid=valid,
        failure_flag=flag,
    )


def _failed_trial(start_id, start, message, flag) -> FitTrial:
    return FitTrial(
        start_id=int(start_id),
        start=tuple(float(value) for value in start),
        fitted=None,
        optimizer_success=False,
        optimizer_message=message,
        objective=protocol.OBJECTIVE_SENTINEL,
        replay_nll=protocol.OBJECTIVE_SENTINEL,
        replay_error=protocol.OBJECTIVE_SENTINEL,
        projected_gradient_norm=protocol.OBJECTIVE_SENTINEL,
        state_boundary_distance=0.0,
        valid=False,
        failure_flag=flag,
    )
