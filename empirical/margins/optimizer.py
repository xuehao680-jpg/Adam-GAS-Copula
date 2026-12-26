"""Matched-budget multi-start optimizer with replay and KKT diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import minimize

from . import protocol
from .dynamics import CopulaState, DynamicParameters
from .forecasting import (
    CopulaFilterResult,
    filter_copula,
    filter_copula_numba,
)


@dataclass(frozen=True)
class FitTrial:
    start_id: int
    start: tuple[float, ...]
    fitted: tuple[float, ...] | None
    optimizer_success: bool
    optimizer_message: str
    objective: float
    replay_nll: float
    replay_error: float
    projected_gradient_norm: float
    state_boundary_distance: float
    valid: bool
    failure_flag: str


@dataclass(frozen=True)
class CopulaFit:
    family: str
    model: str
    degrees_of_freedom: float
    best_trial: FitTrial
    trials: tuple[FitTrial, ...]
    replay: CopulaFilterResult


def fit_copula(
    pit_pairs: np.ndarray,
    family: str,
    model: str,
    *,
    degrees_of_freedom: float = 8.0,
    use_numba: bool = False,
) -> CopulaFit:
    """Fit one family/model cell using the frozen three-start budget."""

    model = str(model).lower()
    if (
        str(family).lower() == "student_t"
        and float(degrees_of_freedom) not in protocol.STUDENT_T_DF_GRID
    ):
        raise ValueError("Student-t Copula degrees of freedom is outside the frozen grid")
    if model == "static":
        starts = tuple((value,) for value in protocol.STATIC_STARTS)
        bounds = protocol.STATIC_BOUNDS
    elif model in {"gas", "gas_adam"}:
        starts = protocol.DYNAMIC_STARTS
        bounds = protocol.DYNAMIC_BOUNDS
    else:
        raise ValueError("model must be static, gas, or gas_adam")
    pairs = np.asarray(pit_pairs, dtype=float)
    trials = tuple(
        _fit_start(
            pairs,
            family,
            model,
            degrees_of_freedom,
            start_id,
            start,
            bounds,
            use_numba=use_numba,
        )
        for start_id, start in enumerate(starts)
    )
    accepted = [trial for trial in trials if trial.valid]
    if not accepted:
        raise RuntimeError("all frozen Copula starts failed")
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
        family=str(family),
        model=model,
        degrees_of_freedom=float(degrees_of_freedom),
        best_trial=best,
        trials=trials,
        replay=replay,
    )


def _fit_start(
    pairs: np.ndarray,
    family: str,
    model: str,
    degrees_of_freedom: float,
    start_id: int,
    start: tuple[float, ...],
    bounds: tuple[tuple[float, float], ...],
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
            method="L-BFGS-B",
            bounds=bounds,
            options=protocol.OPTIMIZER_OPTIONS,
        )
    except Exception as exc:
        return FitTrial(
            start_id=int(start_id),
            start=tuple(float(value) for value in start),
            fitted=None,
            optimizer_success=False,
            optimizer_message=f"{type(exc).__name__}: {exc}",
            objective=protocol.OBJECTIVE_SENTINEL,
            replay_nll=protocol.OBJECTIVE_SENTINEL,
            replay_error=protocol.OBJECTIVE_SENTINEL,
            projected_gradient_norm=protocol.OBJECTIVE_SENTINEL,
            state_boundary_distance=0.0,
            valid=False,
            failure_flag="SOLVER_EXCEPTION",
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
        state_boundary_distance = float(
            np.min(
                np.minimum(
                    replay.states[:, 0] - protocol.STATE_MIN,
                    protocol.STATE_MAX - replay.states[:, 0],
                )
            )
        )
    except (ValueError, FloatingPointError, OverflowError):
        state_boundary_distance = 0.0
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
        and state_boundary_distance >= protocol.STATE_PATH_MARGIN
    )
    if not result.success:
        flag = "OPTIMIZER_FAILURE"
    elif not finite or replay_nll >= protocol.OBJECTIVE_SENTINEL:
        flag = "NONFINITE_OR_SENTINEL"
    elif not replay_ok:
        flag = "REPLAY_MISMATCH"
    elif kkt > protocol.KKT_TOLERANCE:
        flag = "KKT_FAILURE"
    elif state_boundary_distance < protocol.STATE_PATH_MARGIN:
        flag = "STATE_BOUNDARY_FAILURE"
    else:
        flag = "OK"
    return FitTrial(
        start_id=int(start_id),
        start=tuple(float(value) for value in start),
        fitted=vector if finite else None,
        optimizer_success=bool(result.success),
        optimizer_message=str(result.message),
        objective=reported,
        replay_nll=replay_nll,
        replay_error=replay_error,
        projected_gradient_norm=kkt,
        state_boundary_distance=state_boundary_distance,
        valid=valid,
        failure_flag=flag,
    )


def _objective(
    vector: np.ndarray,
    pairs: np.ndarray,
    family: str,
    model: str,
    degrees_of_freedom: float,
    *,
    use_numba: bool = False,
) -> float:
    try:
        replay = _replay(
            pairs,
            family,
            model,
            vector,
            degrees_of_freedom,
            use_numba=use_numba,
        )
        value = replay.negative_log_likelihood
    except (ValueError, FloatingPointError, OverflowError):
        return protocol.OBJECTIVE_SENTINEL
    return (
        float(value)
        if math.isfinite(value) and value < protocol.OBJECTIVE_SENTINEL
        else protocol.OBJECTIVE_SENTINEL
    )


def _replay(
    pairs: np.ndarray,
    family: str,
    model: str,
    vector: tuple[float, ...] | np.ndarray,
    degrees_of_freedom: float,
    *,
    use_numba: bool = False,
) -> CopulaFilterResult:
    values = np.asarray(vector, dtype=float)
    if model == "static":
        if values.shape != (1,):
            raise ValueError("static parameter vector must contain one state")
        return _run_filter(
            pairs,
            family,
            model,
            CopulaState(float(values[0])),
            None,
            degrees_of_freedom,
            use_numba,
        )
    if values.shape != (3,):
        raise ValueError("dynamic parameter vector must contain omega, beta, gamma")
    long_run_state, beta, gamma = values
    parameters = DynamicParameters((1.0 - beta) * long_run_state, beta, gamma)
    return _run_filter(
        pairs,
        family,
        model,
        CopulaState(float(long_run_state)),
        parameters,
        degrees_of_freedom,
        use_numba,
    )


def _run_filter(
    pairs: np.ndarray,
    family: str,
    model: str,
    state: CopulaState,
    parameters: DynamicParameters | None,
    degrees_of_freedom: float,
    use_numba: bool,
) -> CopulaFilterResult:
    if use_numba:
        return filter_copula_numba(
            pairs,
            family,
            model,
            state,
            parameters,
            degrees_of_freedom=degrees_of_freedom,
        )
    return filter_copula(
        pairs,
        family,
        model,
        state,
        parameters,
        degrees_of_freedom=degrees_of_freedom,
    )


def _finite_difference_gradient(
    objective,
    vector: np.ndarray,
    bounds: tuple[tuple[float, float], ...],
) -> np.ndarray:
    gradient = np.empty_like(vector)
    for index, (lower, upper) in enumerate(bounds):
        scale = max(1.0, abs(vector[index]))
        step = 1e-5 * scale
        left = vector.copy()
        right = vector.copy()
        left[index] = max(lower, vector[index] - step)
        right[index] = min(upper, vector[index] + step)
        width = right[index] - left[index]
        if width <= 0.0:
            gradient[index] = 0.0
        else:
            gradient[index] = (objective(right) - objective(left)) / width
    return gradient


def _projected_gradient(
    vector: np.ndarray,
    gradient: np.ndarray,
    bounds: tuple[tuple[float, float], ...],
) -> np.ndarray:
    result = gradient.copy()
    tolerance = 1e-7
    for index, (lower, upper) in enumerate(bounds):
        if vector[index] <= lower + tolerance:
            result[index] = min(gradient[index], 0.0)
        elif vector[index] >= upper - tolerance:
            result[index] = max(gradient[index], 0.0)
    return result
