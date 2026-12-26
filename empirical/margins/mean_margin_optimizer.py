"""Joint mean and exact-A1 variance optimizer for H19 remediation."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import minimize

from . import margin_fit_protocol as fit_protocol
from . import margin_mean_protocol
from . import protocol
from .margin_means import MeanParameters, conditional_mean_path
from .margin_optimizer import MarginEndpoint, MarginFitFailure, _starts
from .margins import (
    MarginFilterResult,
    MarginParameters,
    NumericalFailure,
    filter_margin,
)


@dataclass(frozen=True)
class MeanMarginCandidateFit:
    mean_specification: str
    mean_parameters: MeanParameters
    distribution: str
    shape: float
    margin_parameters: MarginParameters
    calibration_nll: float
    validation_nll: float
    validation_mean_nll: float
    best_endpoint: MarginEndpoint
    endpoints: tuple[MarginEndpoint, ...]
    calibration_replay: MarginFilterResult
    full_replay: MarginFilterResult


def _mean_start(returns: np.ndarray, specification: str) -> tuple[float, ...]:
    sample_mean = float(
        np.clip(
            np.mean(returns),
            *margin_mean_protocol.MEAN_INTERCEPT_BOUNDS,
        )
    )
    if specification == "constant":
        return (sample_mean,)
    design = np.column_stack((np.ones(len(returns) - 1), returns[:-1]))
    intercept, ar1 = np.linalg.lstsq(design, returns[1:], rcond=None)[0]
    ar1 = float(np.clip(ar1, *margin_mean_protocol.AR1_BOUNDS))
    intercept = float(
        np.clip(
            intercept,
            *margin_mean_protocol.MEAN_INTERCEPT_BOUNDS,
        )
    )
    return intercept, ar1


def _bounds(specification: str) -> tuple[tuple[float, float], ...]:
    mean_bounds = (
        (margin_mean_protocol.MEAN_INTERCEPT_BOUNDS,)
        if specification == "constant"
        else (
            margin_mean_protocol.MEAN_INTERCEPT_BOUNDS,
            margin_mean_protocol.AR1_BOUNDS,
        )
    )
    return tuple(mean_bounds) + fit_protocol.PARAMETER_BOUNDS


def _split(vector, specification: str) -> tuple[MeanParameters, MarginParameters]:
    values = tuple(float(value) for value in vector)
    if specification == "constant" and len(values) == 5:
        mean = MeanParameters("constant", intercept=values[0])
        margin = MarginParameters.from_canonical(values[1:])
    elif specification == "ar1" and len(values) == 6:
        mean = MeanParameters("ar1", intercept=values[0], ar1=values[1])
        margin = MarginParameters.from_canonical(values[2:])
    else:
        raise ValueError("joint mean-margin vector has invalid dimension")
    return mean, margin


def _replay(
    returns: np.ndarray,
    vector,
    specification: str,
    distribution: str,
    shape: float,
) -> MarginFilterResult:
    mean, margin = _split(vector, specification)
    means = conditional_mean_path(returns, mean)
    return filter_margin(
        returns,
        margin,
        "exact_a1",
        distribution=distribution,
        shape=shape,
        conditional_mean=means,
    )


def _objective(vector, returns, specification, distribution, shape) -> float:
    try:
        value = _replay(returns, vector, specification, distribution, shape).negative_log_likelihood
    except (ValueError, NumericalFailure, FloatingPointError, OverflowError):
        return fit_protocol.OBJECTIVE_SENTINEL
    return (
        float(value)
        if math.isfinite(value) and value < fit_protocol.OBJECTIVE_SENTINEL
        else fit_protocol.OBJECTIVE_SENTINEL
    )


def _projected_gradient(objective, vector, bounds) -> float:
    vector = np.asarray(vector, dtype=float)
    gradient = np.empty_like(vector)
    for index, (lower, upper) in enumerate(bounds):
        step = 1e-5 * max(1.0, abs(vector[index]))
        left, right = vector.copy(), vector.copy()
        left[index] = max(lower, vector[index] - step)
        right[index] = min(upper, vector[index] + step)
        gradient[index] = (objective(right) - objective(left)) / (right[index] - left[index])
        if vector[index] <= lower + 1e-7:
            gradient[index] = min(gradient[index], 0.0)
        elif vector[index] >= upper - 1e-7:
            gradient[index] = max(gradient[index], 0.0)
    return float(np.max(np.abs(gradient)))


def _endpoint(result, start_id, solver, start, objective, bounds, replay):
    vector = tuple(float(value) for value in result.x)
    replay_nll = float(objective(np.asarray(vector)))
    solver_nll = float(result.fun)
    replay_error = abs(replay_nll - solver_nll)
    kkt = _projected_gradient(objective, vector, bounds)
    try:
        result_path = replay(vector)
        boundary = float(
            np.min(
                np.minimum(
                    result_path.log_variance - protocol.MARGIN_STATE_MIN,
                    protocol.MARGIN_STATE_MAX - result_path.log_variance,
                )
            )
        )
    except (ValueError, NumericalFailure, FloatingPointError, OverflowError):
        boundary = 0.0
    finite = all(
        math.isfinite(value)
        for value in (replay_nll, solver_nll, replay_error, kkt, boundary, *vector)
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


def fit_mean_margin_candidate(
    calibration_returns,
    validation_returns,
    mean_specification: str,
    distribution: str,
    shape: float,
) -> MeanMarginCandidateFit:
    calibration = np.asarray(calibration_returns, dtype=float)
    validation = np.asarray(validation_returns, dtype=float)
    specification = str(mean_specification).lower()
    if specification not in {"constant", "ar1"}:
        raise ValueError("joint optimizer supports constant or ar1 mean")
    if (
        calibration.ndim != 1
        or validation.ndim != 1
        or len(calibration) < fit_protocol.MIN_CALIBRATION_ROWS
        or len(validation) < fit_protocol.MIN_VALIDATION_ROWS
        or np.any(~np.isfinite(calibration))
        or np.any(~np.isfinite(validation))
    ):
        raise ValueError("development samples fail the frozen gate")
    if (
        distribution not in fit_protocol.DISTRIBUTION_SHAPES
        or float(shape) not in fit_protocol.DISTRIBUTION_SHAPES[distribution]
    ):
        raise ValueError("distribution/shape outside frozen grid")
    bounds = _bounds(specification)
    mean_start = _mean_start(calibration, specification)
    starts = tuple(mean_start + margin_start for margin_start in _starts(calibration))
    objective = lambda vector: _objective(
        vector, calibration, specification, distribution, float(shape)
    )
    replay = lambda vector: _replay(calibration, vector, specification, distribution, float(shape))
    endpoints = []
    for start_id, start in enumerate(starts):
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
                    np.asarray(start),
                    method=solver,
                    bounds=bounds,
                    options=options,
                )
                endpoint = _endpoint(
                    result,
                    start_id,
                    solver,
                    start,
                    objective,
                    bounds,
                    replay,
                )
            except Exception as exc:
                endpoint = MarginEndpoint(
                    start_id,
                    solver,
                    start,
                    None,
                    False,
                    f"{type(exc).__name__}: {exc}",
                    fit_protocol.OBJECTIVE_SENTINEL,
                    fit_protocol.OBJECTIVE_SENTINEL,
                    fit_protocol.OBJECTIVE_SENTINEL,
                    fit_protocol.OBJECTIVE_SENTINEL,
                    0.0,
                    False,
                    "SOLVER_EXCEPTION",
                )
            endpoints.append(endpoint)
    accepted = [endpoint for endpoint in endpoints if endpoint.valid]
    if not accepted:
        raise MarginFitFailure(tuple(endpoints))
    best = min(accepted, key=lambda item: (item.replay_nll, item.start_id, item.solver))
    mean, margin = _split(best.fitted, specification)
    calibration_replay = _replay(
        calibration, best.fitted, specification, distribution, float(shape)
    )
    full = np.concatenate((calibration, validation))
    full_replay = _replay(full, best.fitted, specification, distribution, float(shape))
    validation_nll = -float(math.fsum(map(float, full_replay.log_density[len(calibration) :])))
    return MeanMarginCandidateFit(
        mean_specification=specification,
        mean_parameters=mean,
        distribution=distribution,
        shape=float(shape),
        margin_parameters=margin,
        calibration_nll=calibration_replay.negative_log_likelihood,
        validation_nll=validation_nll,
        validation_mean_nll=validation_nll / len(validation),
        best_endpoint=best,
        endpoints=tuple(endpoints),
        calibration_replay=calibration_replay,
        full_replay=full_replay,
    )
