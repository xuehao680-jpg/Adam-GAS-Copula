"""Matched, auditable optimizer for H19 exact-A1 development margins."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import minimize

from . import margin_fit_protocol as fit_protocol
from . import protocol
from .margins import (
    MarginFilterResult,
    MarginParameters,
    NumericalFailure,
    filter_margin,
)


@dataclass(frozen=True)
class MarginEndpoint:
    start_id: int
    solver: str
    start: tuple[float, ...]
    fitted: tuple[float, ...] | None
    optimizer_success: bool
    optimizer_message: str
    solver_nll: float
    replay_nll: float
    replay_error: float
    projected_gradient_norm: float
    state_boundary_distance: float
    valid: bool
    failure_flag: str


@dataclass(frozen=True)
class MarginCandidateFit:
    distribution: str
    shape: float
    parameters: MarginParameters
    calibration_nll: float
    validation_nll: float
    validation_mean_nll: float
    best_endpoint: MarginEndpoint
    endpoints: tuple[MarginEndpoint, ...]
    calibration_replay: MarginFilterResult
    full_replay: MarginFilterResult


class MarginFitFailure(RuntimeError):
    """All matched endpoints failed while preserving their diagnostics."""

    def __init__(self, endpoints: tuple[MarginEndpoint, ...]):
        self.endpoints = endpoints
        flags = ",".join(endpoint.failure_flag for endpoint in endpoints)
        super().__init__(f"all exact-A1 endpoints failed: {flags}")


def _starts(returns: np.ndarray) -> tuple[tuple[float, ...], ...]:
    variance = max(float(np.var(returns, ddof=0)), math.exp(protocol.MARGIN_STATE_MIN))
    long_run = float(
        np.clip(
            math.log(variance),
            protocol.MARGIN_STATE_MIN + 1.0,
            protocol.MARGIN_STATE_MAX - 1.0,
        )
    )
    return tuple(
        ((1.0 - beta) * long_run, beta, gamma, delta)
        for beta, gamma, delta in fit_protocol.START_TEMPLATES
    )


def _replay(
    returns: np.ndarray,
    vector: np.ndarray | tuple[float, ...],
    distribution: str,
    shape: float,
) -> MarginFilterResult:
    parameters = MarginParameters.from_canonical(vector)
    return filter_margin(
        returns,
        parameters,
        fit_protocol.CONVENTION,
        distribution=distribution,
        shape=shape,
    )


def _objective(
    vector: np.ndarray,
    returns: np.ndarray,
    distribution: str,
    shape: float,
) -> float:
    try:
        value = _replay(returns, vector, distribution, shape).negative_log_likelihood
    except (ValueError, NumericalFailure, FloatingPointError, OverflowError):
        return fit_protocol.OBJECTIVE_SENTINEL
    return (
        float(value)
        if math.isfinite(value) and value < fit_protocol.OBJECTIVE_SENTINEL
        else fit_protocol.OBJECTIVE_SENTINEL
    )


def _finite_difference_gradient(objective, vector: np.ndarray) -> np.ndarray:
    gradient = np.empty_like(vector)
    for index, (lower, upper) in enumerate(fit_protocol.PARAMETER_BOUNDS):
        step = 1e-5 * max(1.0, abs(vector[index]))
        left, right = vector.copy(), vector.copy()
        left[index] = max(lower, vector[index] - step)
        right[index] = min(upper, vector[index] + step)
        width = right[index] - left[index]
        gradient[index] = 0.0 if width <= 0.0 else (objective(right) - objective(left)) / width
    return gradient


def _projected_gradient(vector: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    projected = gradient.copy()
    for index, (lower, upper) in enumerate(fit_protocol.PARAMETER_BOUNDS):
        if vector[index] <= lower + 1e-7:
            projected[index] = min(gradient[index], 0.0)
        elif vector[index] >= upper - 1e-7:
            projected[index] = max(gradient[index], 0.0)
    return projected


def _endpoint(
    result,
    start_id: int,
    solver: str,
    start: tuple[float, ...],
    objective,
    returns: np.ndarray,
    distribution: str,
    shape: float,
) -> MarginEndpoint:
    vector = tuple(float(value) for value in result.x)
    replay_nll = float(objective(np.asarray(vector)))
    solver_nll = float(result.fun)
    replay_error = abs(replay_nll - solver_nll)
    gradient = _finite_difference_gradient(objective, np.asarray(vector))
    kkt = float(np.max(np.abs(_projected_gradient(np.asarray(vector), gradient))))
    try:
        replay = _replay(returns, vector, distribution, shape)
        boundary = float(
            np.min(
                np.minimum(
                    replay.log_variance - protocol.MARGIN_STATE_MIN,
                    protocol.MARGIN_STATE_MAX - replay.log_variance,
                )
            )
        )
    except (ValueError, NumericalFailure, FloatingPointError, OverflowError):
        boundary = 0.0
    finite = all(
        math.isfinite(value)
        for value in (solver_nll, replay_nll, replay_error, kkt, boundary, *vector)
    )
    replay_ok = replay_error <= fit_protocol.REPLAY_TOLERANCE * (1.0 + abs(replay_nll))
    valid = bool(
        result.success
        and finite
        and replay_nll < fit_protocol.OBJECTIVE_SENTINEL
        and replay_ok
        and kkt <= fit_protocol.KKT_TOLERANCE
        and boundary >= fit_protocol.STATE_PATH_MARGIN
    )
    if not result.success:
        flag = "OPTIMIZER_FAILURE"
    elif not finite or replay_nll >= fit_protocol.OBJECTIVE_SENTINEL:
        flag = "NONFINITE_OR_SENTINEL"
    elif not replay_ok:
        flag = "REPLAY_MISMATCH"
    elif kkt > fit_protocol.KKT_TOLERANCE:
        flag = "KKT_FAILURE"
    elif boundary < fit_protocol.STATE_PATH_MARGIN:
        flag = "STATE_BOUNDARY_FAILURE"
    else:
        flag = "OK"
    return MarginEndpoint(
        start_id=start_id,
        solver=solver,
        start=start,
        fitted=vector if finite else None,
        optimizer_success=bool(result.success),
        optimizer_message=str(result.message),
        solver_nll=solver_nll,
        replay_nll=replay_nll,
        replay_error=replay_error,
        projected_gradient_norm=kkt,
        state_boundary_distance=boundary,
        valid=valid,
        failure_flag=flag,
    )


def _failed_endpoint(
    start_id: int, solver: str, start: tuple[float, ...], exc: Exception
) -> MarginEndpoint:
    return MarginEndpoint(
        start_id=start_id,
        solver=solver,
        start=start,
        fitted=None,
        optimizer_success=False,
        optimizer_message=f"{type(exc).__name__}: {exc}",
        solver_nll=fit_protocol.OBJECTIVE_SENTINEL,
        replay_nll=fit_protocol.OBJECTIVE_SENTINEL,
        replay_error=fit_protocol.OBJECTIVE_SENTINEL,
        projected_gradient_norm=fit_protocol.OBJECTIVE_SENTINEL,
        state_boundary_distance=0.0,
        valid=False,
        failure_flag="SOLVER_EXCEPTION",
    )


def fit_margin_candidate(
    calibration_returns,
    validation_returns,
    distribution: str,
    shape: float,
) -> MarginCandidateFit:
    """Fit on calibration and score validation using a continuous replay."""

    calibration = np.asarray(calibration_returns, dtype=float)
    validation = np.asarray(validation_returns, dtype=float)
    if (
        calibration.ndim != 1
        or validation.ndim != 1
        or len(calibration) < fit_protocol.MIN_CALIBRATION_ROWS
        or len(validation) < fit_protocol.MIN_VALIDATION_ROWS
        or np.any(~np.isfinite(calibration))
        or np.any(~np.isfinite(validation))
    ):
        raise ValueError("development margin samples fail the frozen size/domain gate")
    if (
        distribution not in fit_protocol.DISTRIBUTION_SHAPES
        or float(shape) not in fit_protocol.DISTRIBUTION_SHAPES[distribution]
    ):
        raise ValueError("distribution/shape is outside the frozen development grid")

    objective = lambda vector: _objective(vector, calibration, distribution, float(shape))
    endpoints: list[MarginEndpoint] = []
    for start_id, start in enumerate(_starts(calibration)):
        for solver in fit_protocol.SOLVER_SEQUENCE:
            options = {
                "Powell": fit_protocol.POWELL_OPTIONS,
                "L-BFGS-B": fit_protocol.LBFGSB_OPTIONS,
                "SLSQP": fit_protocol.SLSQP_OPTIONS,
                "Nelder-Mead": fit_protocol.NELDER_MEAD_OPTIONS,
            }[solver]
            try:
                result = minimize(
                    objective,
                    np.asarray(start, dtype=float),
                    method=solver,
                    bounds=fit_protocol.PARAMETER_BOUNDS,
                    options=options,
                )
                endpoint = _endpoint(
                    result,
                    start_id,
                    solver,
                    start,
                    objective,
                    calibration,
                    distribution,
                    float(shape),
                )
            except Exception as exc:
                endpoint = _failed_endpoint(start_id, solver, start, exc)
            endpoints.append(endpoint)
    accepted = [endpoint for endpoint in endpoints if endpoint.valid]
    if not accepted:
        raise MarginFitFailure(tuple(endpoints))
    best = min(
        accepted,
        key=lambda endpoint: (
            endpoint.replay_nll,
            endpoint.start_id,
            endpoint.solver,
        ),
    )
    parameters = MarginParameters.from_canonical(best.fitted)
    calibration_replay = _replay(calibration, best.fitted, distribution, float(shape))
    full = np.concatenate((calibration, validation))
    full_replay = _replay(full, best.fitted, distribution, float(shape))
    validation_nll = -float(math.fsum(map(float, full_replay.log_density[len(calibration) :])))
    return MarginCandidateFit(
        distribution=distribution,
        shape=float(shape),
        parameters=parameters,
        calibration_nll=calibration_replay.negative_log_likelihood,
        validation_nll=validation_nll,
        validation_mean_nll=validation_nll / len(validation),
        best_endpoint=best,
        endpoints=tuple(endpoints),
        calibration_replay=calibration_replay,
        full_replay=full_replay,
    )
