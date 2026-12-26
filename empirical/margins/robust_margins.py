"""Auditable GJR-GARCH and EGARCH robustness margins for H19."""

from __future__ import annotations

from dataclasses import dataclass
import math

import arch
from arch import arch_model
import numpy as np
from scipy.optimize import linprog

from . import protocol, robust_margin_protocol


@dataclass(frozen=True)
class RobustMarginPath:
    forecast_variance: np.ndarray
    standardized_residual: np.ndarray
    pit: np.ndarray
    log_density: np.ndarray


@dataclass(frozen=True)
class RobustMarginEndpoint:
    start_id: int
    start: tuple[float, ...]
    fitted: tuple[float, ...] | None
    optimizer_success: bool
    optimizer_message: str
    solver_nll: float
    replay_nll: float
    replay_error: float
    kkt_directional_violation: float
    minimum_constraint_slack: float
    minimum_forecast_variance: float
    valid: bool
    failure_flag: str


@dataclass(frozen=True)
class RobustMarginCandidateFit:
    model: str
    distribution: str
    parameter_names: tuple[str, ...]
    parameters: tuple[float, ...]
    calibration_nll: float
    validation_nll: float
    validation_mean_nll: float
    best_endpoint: RobustMarginEndpoint
    endpoints: tuple[RobustMarginEndpoint, ...]
    calibration_replay: RobustMarginPath
    full_replay: RobustMarginPath


class RobustMarginFitFailure(RuntimeError):
    def __init__(self, endpoints: tuple[RobustMarginEndpoint, ...]):
        self.endpoints = endpoints
        super().__init__("no robust-margin endpoint passed the frozen gate")


def _engine_names(model: str, distribution: str) -> tuple[str, str]:
    model = str(model).lower()
    distribution = str(distribution).lower()
    if model not in robust_margin_protocol.MODELS:
        raise ValueError("model must be gjr_garch or egarch")
    if distribution not in robust_margin_protocol.DISTRIBUTIONS:
        raise ValueError("distribution must be normal, student_t, or ged")
    return (
        "GARCH" if model == "gjr_garch" else "EGARCH",
        {"normal": "normal", "student_t": "t", "ged": "ged"}[distribution],
    )


def _model(returns, model: str, distribution: str):
    volatility, innovation = _engine_names(model, distribution)
    return arch_model(
        np.asarray(returns, dtype=float),
        mean="Zero",
        vol=volatility,
        p=1,
        o=1,
        q=1,
        power=2.0,
        dist=innovation,
        rescale=False,
    )


def _geometry(engine, returns):
    returns = np.asarray(returns, dtype=float)
    volatility_bounds = engine.volatility.bounds(returns)
    distribution_bounds = engine.distribution.bounds(returns)
    bounds = tuple(volatility_bounds) + tuple(distribution_bounds)
    volatility_a, volatility_b = engine.volatility.constraints()
    distribution_a, distribution_b = engine.distribution.constraints()
    dimension = len(bounds)
    rows, targets = [], []
    for matrix, vector, offset in (
        (volatility_a, volatility_b, 0),
        (distribution_a, distribution_b, len(volatility_bounds)),
    ):
        for row, target in zip(matrix, vector, strict=True):
            expanded = np.zeros(dimension)
            expanded[offset : offset + len(row)] = row
            rows.append(expanded)
            targets.append(target)
    matrix = np.asarray(rows, dtype=float).reshape((-1, dimension))
    return bounds, matrix, np.asarray(targets, dtype=float)


def _base_start(engine, returns) -> np.ndarray:
    returns = np.asarray(returns, dtype=float)
    volatility = engine.volatility.starting_values(returns)
    variance = np.empty_like(returns)
    engine.volatility.compute_variance(
        volatility,
        returns,
        variance,
        engine.volatility.backcast(returns),
        engine.volatility.variance_bounds(returns),
    )
    distribution = engine.distribution.starting_values(returns / np.sqrt(variance))
    return np.concatenate((volatility, distribution))


def _starts(returns, model: str, distribution: str) -> tuple[tuple[float, ...], ...]:
    returns = np.asarray(returns, dtype=float)
    engine = _model(returns, model, distribution)
    base = _base_start(engine, returns)
    variance = max(float(np.var(returns)), 1e-8)
    suffix = tuple(float(value) for value in base[4:])
    if model == "gjr_garch":
        templates = (
            tuple(float(value) for value in base[:4]),
            (0.075 * variance, 0.05, 0.05, 0.85),
            (0.15 * variance, 0.10, 0.10, 0.70),
        )
    else:
        templates = (
            tuple(float(value) for value in base[:4]),
            (0.10 * math.log(variance), 0.10, -0.05, 0.90),
            (0.25 * math.log(variance), 0.20, -0.10, 0.75),
        )
    return tuple(template + suffix for template in templates)


def replay_robust_margin(returns, model: str, distribution: str, parameters) -> RobustMarginPath:
    returns = np.asarray(returns, dtype=float)
    if returns.ndim != 1 or len(returns) < 2 or np.any(~np.isfinite(returns)):
        raise ValueError("returns must be a finite one-dimensional path")
    engine = _model(returns, model, distribution)
    parameters = np.asarray(parameters, dtype=float)
    if parameters.shape != (len(engine._all_parameter_names()),):
        raise ValueError("parameter vector has the wrong dimension")
    fixed = engine.fix(parameters)
    variance = np.asarray(fixed.conditional_volatility, dtype=float) ** 2
    standardized = returns / np.sqrt(variance)
    distribution_parameters = parameters[4:]
    pit = np.asarray(
        engine.distribution.cdf(standardized, distribution_parameters),
        dtype=float,
    )
    pit = np.clip(pit, protocol.PIT_EPSILON, 1.0 - protocol.PIT_EPSILON)
    log_density = np.asarray(
        engine.distribution.loglikelihood(
            distribution_parameters,
            returns,
            variance,
            individual=True,
        ),
        dtype=float,
    )
    if any(
        np.any(~np.isfinite(value)) for value in (variance, standardized, pit, log_density)
    ) or np.any(variance <= 0.0):
        raise FloatingPointError("robust-margin replay is non-finite")
    return RobustMarginPath(variance, standardized, pit, log_density)


def _objective(returns, model, distribution, parameters) -> float:
    try:
        path = replay_robust_margin(returns, model, distribution, parameters)
        value = -float(math.fsum(map(float, path.log_density)))
    except (ValueError, FloatingPointError, OverflowError):
        return math.inf
    return value if math.isfinite(value) else math.inf


def _finite_difference_gradient(objective, vector, bounds) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    gradient = np.empty_like(vector)
    for index, (lower, upper) in enumerate(bounds):
        step = 1e-5 * max(1.0, abs(vector[index]))
        left = vector.copy()
        right = vector.copy()
        left[index] = max(lower, vector[index] - step)
        right[index] = min(upper, vector[index] + step)
        if right[index] == left[index]:
            gradient[index] = 0.0
        else:
            gradient[index] = (objective(right) - objective(left)) / (right[index] - left[index])
    return gradient


def _kkt_directional_violation(gradient, vector, bounds, matrix, targets) -> float:
    """Return maximum first-order descent over the local feasible cone."""

    gradient = np.asarray(gradient, dtype=float)
    vector = np.asarray(vector, dtype=float)
    direction_bounds = [(-1.0, 1.0) for _ in vector]
    tolerance = robust_margin_protocol.ACTIVE_CONSTRAINT_TOLERANCE
    for index, (lower, upper) in enumerate(bounds):
        low, high = direction_bounds[index]
        if math.isfinite(lower) and vector[index] - lower <= tolerance:
            low = 0.0
        if math.isfinite(upper) and upper - vector[index] <= tolerance:
            high = 0.0
        direction_bounds[index] = (low, high)
    active = matrix @ vector - targets <= tolerance if len(matrix) else np.zeros(0, dtype=bool)
    a_ub = -matrix[active] if np.any(active) else None
    b_ub = np.zeros(int(np.sum(active))) if np.any(active) else None
    result = linprog(
        gradient,
        A_ub=a_ub,
        b_ub=b_ub,
        bounds=direction_bounds,
        method="highs",
    )
    if not result.success or not math.isfinite(result.fun):
        return math.inf
    return float(max(0.0, -result.fun))


def _minimum_slack(vector, bounds, matrix, targets) -> float:
    slacks = list(matrix @ vector - targets)
    for value, (lower, upper) in zip(vector, bounds, strict=True):
        if math.isfinite(lower):
            slacks.append(value - lower)
        if math.isfinite(upper):
            slacks.append(upper - value)
    return float(min(slacks))


def _endpoint(
    result, start_id, start, calibration, model, distribution, engine
) -> RobustMarginEndpoint:
    vector = np.asarray(result.x, dtype=float)
    bounds, matrix, targets = _geometry(engine, calibration)
    solver_nll = float(result.fun)
    replay_nll = _objective(calibration, model, distribution, vector)
    replay_error = abs(solver_nll - replay_nll)
    replay_ok = replay_error <= (
        robust_margin_protocol.REPLAY_RELATIVE_TOLERANCE * (1.0 + abs(replay_nll))
    )
    try:
        path = replay_robust_margin(calibration, model, distribution, vector)
        minimum_variance = float(np.min(path.forecast_variance))
        gradient = _finite_difference_gradient(
            lambda candidate: _objective(calibration, model, distribution, candidate),
            vector,
            bounds,
        )
        kkt = _kkt_directional_violation(gradient, vector, bounds, matrix, targets)
        slack = _minimum_slack(vector, bounds, matrix, targets)
    except Exception:
        minimum_variance, kkt, slack = 0.0, math.inf, -math.inf
    finite = all(
        math.isfinite(value)
        for value in (
            solver_nll,
            replay_nll,
            replay_error,
            kkt,
            slack,
            minimum_variance,
            *vector,
        )
    )
    feasible = slack >= -robust_margin_protocol.ACTIVE_CONSTRAINT_TOLERANCE
    variance_ok = minimum_variance > robust_margin_protocol.MIN_FORECAST_VARIANCE
    valid = bool(
        result.success
        and finite
        and replay_ok
        and feasible
        and variance_ok
        and kkt <= robust_margin_protocol.KKT_DIRECTIONAL_TOLERANCE
    )
    if not result.success:
        flag = "OPTIMIZER_FAILURE"
    elif not finite:
        flag = "NONFINITE"
    elif not replay_ok:
        flag = "REPLAY_MISMATCH"
    elif not feasible:
        flag = "CONSTRAINT_FAILURE"
    elif not variance_ok:
        flag = "VARIANCE_BOUNDARY_FAILURE"
    elif kkt > robust_margin_protocol.KKT_DIRECTIONAL_TOLERANCE:
        flag = "KKT_FAILURE"
    else:
        flag = "OK"
    return RobustMarginEndpoint(
        start_id,
        tuple(float(value) for value in start),
        tuple(float(value) for value in vector) if finite else None,
        bool(result.success),
        str(result.message),
        solver_nll,
        replay_nll,
        replay_error,
        kkt,
        slack,
        minimum_variance,
        valid,
        flag,
    )


def fit_robust_margin_candidate(
    calibration_returns,
    validation_returns,
    model: str,
    distribution: str,
) -> RobustMarginCandidateFit:
    calibration = np.asarray(calibration_returns, dtype=float)
    validation = np.asarray(validation_returns, dtype=float)
    _engine_names(model, distribution)
    if (
        calibration.ndim != 1
        or validation.ndim != 1
        or len(calibration) < robust_margin_protocol.MIN_CALIBRATION_ROWS
        or len(validation) < robust_margin_protocol.MIN_VALIDATION_ROWS
        or np.any(~np.isfinite(calibration))
        or np.any(~np.isfinite(validation))
    ):
        raise ValueError("development samples fail the frozen gate")
    if arch.__version__ != robust_margin_protocol.ENGINE_VERSION:
        raise RuntimeError("arch version differs from the frozen protocol")
    engine = _model(calibration, model, distribution)
    endpoints = []
    for start_id, start in enumerate(_starts(calibration, model, distribution)):
        try:
            result = engine.fit(
                starting_values=np.asarray(start),
                disp="off",
                show_warning=False,
                options=robust_margin_protocol.OPTIMIZER_OPTIONS,
            ).optimization_result
            endpoint = _endpoint(result, start_id, start, calibration, model, distribution, engine)
        except Exception as exc:
            endpoint = RobustMarginEndpoint(
                start_id,
                tuple(start),
                None,
                False,
                f"{type(exc).__name__}: {exc}",
                math.inf,
                math.inf,
                math.inf,
                math.inf,
                -math.inf,
                0.0,
                False,
                "SOLVER_EXCEPTION",
            )
        endpoints.append(endpoint)
    accepted = [endpoint for endpoint in endpoints if endpoint.valid]
    if not accepted:
        raise RobustMarginFitFailure(tuple(endpoints))
    best = min(accepted, key=lambda item: (item.replay_nll, item.start_id))
    parameters = tuple(best.fitted)
    calibration_replay = replay_robust_margin(calibration, model, distribution, parameters)
    full_replay = replay_robust_margin(
        np.concatenate((calibration, validation)),
        model,
        distribution,
        parameters,
    )
    split = len(calibration)
    validation_nll = -float(math.fsum(map(float, full_replay.log_density[split:])))
    return RobustMarginCandidateFit(
        model=model,
        distribution=distribution,
        parameter_names=tuple(engine._all_parameter_names()),
        parameters=parameters,
        calibration_nll=best.replay_nll,
        validation_nll=validation_nll,
        validation_mean_nll=validation_nll / len(validation),
        best_endpoint=best,
        endpoints=tuple(endpoints),
        calibration_replay=calibration_replay,
        full_replay=full_replay,
    )
