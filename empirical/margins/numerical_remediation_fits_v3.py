"""Uniform robust-polish and exact-mean nonsmooth fit adapters for D13 v3."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy.optimize import linprog, minimize

from . import annual_margin_numerical_remediation_protocol_v3_run2 as remediation
from . import margin_fit_protocol
from . import mean_margin_optimizer
from . import robust_margins
from .margin_means import conditional_mean_path
from .margin_optimizer import MarginEndpoint, MarginFitFailure
from .mean_margin_optimizer import MeanMarginCandidateFit
from .robust_margins import RobustMarginCandidateFit, RobustMarginFitFailure
from . import protocol


LAST_REMEDIATION_DETAILS: dict | None = None


@dataclass(frozen=True)
class RemediatedMeanMarginFit(MeanMarginCandidateFit):
    remediation_details: tuple[dict, ...]


@dataclass(frozen=True)
class RemediatedRobustMarginFit(RobustMarginCandidateFit):
    remediation_details: tuple[dict, ...]


def _json_dataclass(value) -> dict:
    record = asdict(value)
    for key in ("start", "fitted"):
        if key in record and record[key] is not None:
            record[key] = [float(item) for item in record[key]]
    return record


def _minimum_linf_hull(left: np.ndarray, right: np.ndarray) -> dict:
    difference = right - left
    matrix, targets = [], []
    for delta, intercept in zip(difference, left, strict=True):
        matrix.extend(((delta, -1.0), (-delta, -1.0)))
        targets.extend((-intercept, intercept))
    result = linprog(
        (0.0, 1.0),
        A_ub=np.asarray(matrix),
        b_ub=np.asarray(targets),
        bounds=((0.0, 1.0), (0.0, None)),
        method="highs",
    )
    if not result.success:
        raise RuntimeError("Clarke convex-hull calculation failed")
    alpha, residual = map(float, result.x)
    return {
        "Alpha": alpha,
        "Minimum_Linf_Residual": residual,
        "Convex_Combination": [float(value) for value in left + alpha * difference],
    }


def _hinge_center(vector, returns, specification, index):
    center = np.asarray(vector, dtype=float).copy()
    if specification == "constant":
        center[0] = returns[index]
        normal = np.asarray((1.0,))
    elif index == 0:
        center[0] = returns[0] * (1.0 - center[1])
        normal = np.asarray(
            (
                1.0 / (1.0 - center[1]),
                center[0] / (1.0 - center[1]) ** 2,
            )
        )
    else:
        normal = np.asarray((1.0, returns[index - 1]))
        center[:2] += (returns[index] - normal @ center[:2]) * normal / (normal @ normal)
    return center, normal


def _side_points(center, returns, specification, index, offset):
    left, right = center.copy(), center.copy()
    if specification == "constant":
        left[0], right[0] = returns[index] - offset, returns[index] + offset
    elif index == 0:
        left[0] = (returns[0] - offset) * (1.0 - center[1])
        right[0] = (returns[0] + offset) * (1.0 - center[1])
    else:
        normal = np.asarray((1.0, returns[index - 1]))
        delta = offset * normal / (normal @ normal)
        left[:2], right[:2] = center[:2] - delta, center[:2] + delta
    return left, right


def _side_gradient(objective, vector, bounds, offset, normal):
    gradient = []
    for index, (lower, upper) in enumerate(bounds):
        if index < len(normal):
            step = (
                remediation.EXACT_MEAN_RULE["Derivative_Step_Fraction"]
                * offset
                / max(abs(normal[index]), 1e-12)
            )
        else:
            step = (
                remediation.EXACT_MEAN_RULE["Derivative_Step_Fraction"]
                * offset
                * max(1.0, abs(vector[index]))
            )
        left, right = vector.copy(), vector.copy()
        left[index] = max(lower, vector[index] - step)
        right[index] = min(upper, vector[index] + step)
        gradient.append((objective(right) - objective(left)) / (right[index] - left[index]))
    return np.asarray(gradient)


def _nonsmooth_endpoint(endpoint, calibration, specification, distribution, shape):
    detail = {
        "Original": _json_dataclass(endpoint),
        "Acceptance_Source": "ORIGINAL_SMOOTH_GATE" if endpoint.valid else "REJECTED",
        "Nonsmooth_Audit": None,
    }
    if endpoint.valid or endpoint.fitted is None:
        return endpoint, detail
    vector = np.asarray(endpoint.fitted)
    mean, _ = mean_margin_optimizer._split(vector, specification)
    residuals = calibration - conditional_mean_path(calibration, mean)
    index = int(np.argmin(np.abs(residuals)))
    distance = float(abs(residuals[index]))
    audit = {
        "Eligible_Original_Failure": bool(
            endpoint.optimizer_success
            and endpoint.failure_flag == remediation.EXACT_MEAN_RULE["Eligible_Original_Failure"]
        ),
        "Nearest_Hinge_Row_Index_Zero_Based": index,
        "Nearest_Hinge_Residual_Distance": distance,
        "Within_Hinge_Tolerance": distance
        <= remediation.EXACT_MEAN_RULE["Hinge_Distance_Tolerance"],
        "Evaluated": False,
        "Pass": False,
        "Failure_Reasons": [],
    }
    if not audit["Eligible_Original_Failure"]:
        audit["Failure_Reasons"].append("ORIGINAL_FAILURE_NOT_ELIGIBLE")
    if not audit["Within_Hinge_Tolerance"]:
        audit["Failure_Reasons"].append("NOT_AT_LEVERAGE_HINGE")
    if audit["Failure_Reasons"]:
        detail["Nonsmooth_Audit"] = audit
        return endpoint, detail
    bounds = mean_margin_optimizer._bounds(specification)
    objective = lambda value: mean_margin_optimizer._objective(
        value, calibration, specification, distribution, shape
    )
    center, normal = _hinge_center(vector, calibration, specification, index)
    parameter_distance = float(np.max(np.abs(center - vector)))
    interior = float(
        min(
            min(value - lower, upper - value)
            for value, (lower, upper) in zip(center, bounds, strict=True)
        )
    )
    center_nll = float(objective(center))
    try:
        replay = mean_margin_optimizer._replay(
            calibration, center, specification, distribution, shape
        )
        boundary = float(
            np.min(
                np.minimum(
                    replay.log_variance - protocol.MARGIN_STATE_MIN,
                    protocol.MARGIN_STATE_MAX - replay.log_variance,
                )
            )
        )
    except Exception:
        boundary = -math.inf
    offset_audit = []
    for offset in remediation.EXACT_MEAN_RULE["Side_Offsets"]:
        left, right = _side_points(center, calibration, specification, index, offset)
        left_nll, right_nll = objective(left), objective(right)
        left_gradient = _side_gradient(objective, left, bounds, offset, normal)
        right_gradient = _side_gradient(objective, right, bounds, offset, normal)
        offset_audit.append(
            {
                "Offset": offset,
                "Left_Directional_NLL_Slope": (left_nll - center_nll) / offset,
                "Right_Directional_NLL_Slope": (right_nll - center_nll) / offset,
                "Left_Smooth_Gradient": [float(value) for value in left_gradient],
                "Right_Smooth_Gradient": [float(value) for value in right_gradient],
                **_minimum_linf_hull(left_gradient, right_gradient),
            }
        )
    if parameter_distance > remediation.EXACT_MEAN_RULE["Hinge_Distance_Tolerance"]:
        audit["Failure_Reasons"].append("HINGE_PROJECTION_TOO_LARGE")
    if (
        abs(center_nll - endpoint.replay_nll)
        > remediation.EXACT_MEAN_RULE["Hinge_Projection_NLL_Tolerance"]
    ):
        audit["Failure_Reasons"].append("HINGE_PROJECTION_NLL_DRIFT")
    if interior < remediation.EXACT_MEAN_RULE["Parameter_Interior_Tolerance"]:
        audit["Failure_Reasons"].append("PARAMETER_NOT_INTERIOR")
    if boundary < margin_fit_protocol.STATE_PATH_MARGIN:
        audit["Failure_Reasons"].append("STATE_BOUNDARY_FAILURE")
    if any(
        item[key] <= 0.0
        for item in offset_audit
        for key in ("Left_Directional_NLL_Slope", "Right_Directional_NLL_Slope")
    ):
        audit["Failure_Reasons"].append("FEASIBLE_SIDE_DESCENT")
    if any(
        item["Minimum_Linf_Residual"] > remediation.EXACT_MEAN_RULE["Clarke_Linf_Tolerance"]
        for item in offset_audit
    ):
        audit["Failure_Reasons"].append("CLARKE_STATIONARITY_FAILURE")
    audit.update(
        {
            "Evaluated": True,
            "Hinge_Parameter_Projection_Linf": parameter_distance,
            "Hinge_Center_NLL": center_nll,
            "Hinge_Center_NLL_Change": center_nll - endpoint.replay_nll,
            "Minimum_Parameter_Bound_Distance": interior,
            "Hinge_Center_State_Boundary_Distance": boundary,
            "Hinge_Center_Parameters": [float(value) for value in center],
            "Offset_Audit": offset_audit,
        }
    )
    audit["Pass"] = not audit["Failure_Reasons"]
    detail["Nonsmooth_Audit"] = audit
    if not audit["Pass"]:
        return endpoint, detail
    replay_error = abs(float(endpoint.solver_nll) - center_nll)
    accepted = MarginEndpoint(
        start_id=endpoint.start_id,
        solver=endpoint.solver,
        start=endpoint.start,
        fitted=tuple(float(value) for value in center),
        optimizer_success=endpoint.optimizer_success,
        optimizer_message=endpoint.optimizer_message,
        solver_nll=endpoint.solver_nll,
        replay_nll=center_nll,
        replay_error=replay_error,
        projected_gradient_norm=endpoint.projected_gradient_norm,
        state_boundary_distance=boundary,
        valid=True,
        failure_flag="OK_NONSMOOTH_CLARKE",
    )
    detail["Acceptance_Source"] = "NONSMOOTH_CLARKE_GATE"
    return accepted, detail


def fit_mean_margin_candidate_v3(
    calibration_returns,
    validation_returns,
    mean_specification,
    distribution,
    shape,
):
    global LAST_REMEDIATION_DETAILS
    calibration = np.asarray(calibration_returns, dtype=float)
    validation = np.asarray(validation_returns, dtype=float)
    try:
        original_fit = mean_margin_optimizer.fit_mean_margin_candidate(
            calibration, validation, mean_specification, distribution, shape
        )
        original_endpoints = original_fit.endpoints
    except MarginFitFailure as exc:
        original_fit = None
        original_endpoints = exc.endpoints
    remediated, details = zip(
        *(
            _nonsmooth_endpoint(
                endpoint,
                calibration,
                mean_specification,
                distribution,
                float(shape),
            )
            for endpoint in original_endpoints
        ),
        strict=True,
    )
    LAST_REMEDIATION_DETAILS = {
        "Rule": "EXACT_MEAN_ORIGINAL_GATE_PLUS_NONSMOOTH_CLARKE",
        "Endpoint_Details": list(details),
        "Original_Valid_Endpoints": sum(item.valid for item in original_endpoints),
        "Remediated_Valid_Endpoints": sum(item.valid for item in remediated),
    }
    accepted = [endpoint for endpoint in remediated if endpoint.valid]
    if not accepted:
        raise MarginFitFailure(tuple(remediated))
    best = min(accepted, key=lambda item: (item.replay_nll, item.start_id, item.solver))
    mean, margin = mean_margin_optimizer._split(best.fitted, mean_specification)
    calibration_replay = mean_margin_optimizer._replay(
        calibration, best.fitted, mean_specification, distribution, float(shape)
    )
    full_replay = mean_margin_optimizer._replay(
        np.concatenate((calibration, validation)),
        best.fitted,
        mean_specification,
        distribution,
        float(shape),
    )
    validation_nll = -float(math.fsum(map(float, full_replay.log_density[len(calibration) :])))
    return RemediatedMeanMarginFit(
        mean_specification=mean_specification,
        mean_parameters=mean,
        distribution=distribution,
        shape=float(shape),
        margin_parameters=margin,
        calibration_nll=calibration_replay.negative_log_likelihood,
        validation_nll=validation_nll,
        validation_mean_nll=validation_nll / len(validation),
        best_endpoint=best,
        endpoints=tuple(remediated),
        calibration_replay=calibration_replay,
        full_replay=full_replay,
        remediation_details=tuple(details),
    )


def fit_robust_margin_candidate_v3(calibration_returns, validation_returns, model, distribution):
    global LAST_REMEDIATION_DETAILS
    calibration = np.asarray(calibration_returns, dtype=float)
    validation = np.asarray(validation_returns, dtype=float)
    try:
        original_fit = robust_margins.fit_robust_margin_candidate(
            calibration, validation, model, distribution
        )
        original_endpoints = original_fit.endpoints
    except RobustMarginFitFailure as exc:
        original_fit = None
        original_endpoints = exc.endpoints
    engine = robust_margins._model(calibration, model, distribution)
    bounds, matrix, targets = robust_margins._geometry(engine, calibration)
    objective = lambda value: robust_margins._objective(calibration, model, distribution, value)
    constraint = {
        "type": "ineq",
        "fun": lambda value: matrix @ value - targets,
        "jac": lambda value: matrix,
    }
    polished, details = [], []
    for endpoint in original_endpoints:
        detail = {"Original": _json_dataclass(endpoint), "Polish_Attempted": False}
        if endpoint.fitted is None:
            polished.append(endpoint)
            details.append(detail)
            continue
        start = np.asarray(endpoint.fitted)
        result = minimize(
            objective,
            start,
            method=remediation.ROBUST_RULE["Polish_Method"],
            bounds=bounds,
            constraints=constraint,
            options=remediation.ROBUST_RULE["Polish_Options"],
        )
        candidate = robust_margins._endpoint(
            result,
            endpoint.start_id,
            endpoint.start,
            calibration,
            model,
            distribution,
            engine,
        )
        detail.update(
            {
                "Polish_Attempted": True,
                "Polish_Start_Parameters": [float(value) for value in start],
                "Polished": _json_dataclass(candidate),
                "NLL_Change": candidate.replay_nll - endpoint.replay_nll,
            }
        )
        polished.append(candidate)
        details.append(detail)
    LAST_REMEDIATION_DETAILS = {
        "Rule": "ROBUST_UNIFORM_HIGH_PRECISION_SLSQP_POLISH",
        "Endpoint_Details": details,
        "Original_Valid_Endpoints": sum(item.valid for item in original_endpoints),
        "Remediated_Valid_Endpoints": sum(item.valid for item in polished),
    }
    accepted = [endpoint for endpoint in polished if endpoint.valid]
    if not accepted:
        raise RobustMarginFitFailure(tuple(polished))
    best = min(accepted, key=lambda item: (item.replay_nll, item.start_id))
    parameters = tuple(best.fitted)
    calibration_replay = robust_margins.replay_robust_margin(
        calibration, model, distribution, parameters
    )
    full_replay = robust_margins.replay_robust_margin(
        np.concatenate((calibration, validation)), model, distribution, parameters
    )
    validation_nll = -float(math.fsum(map(float, full_replay.log_density[len(calibration) :])))
    return RemediatedRobustMarginFit(
        model=model,
        distribution=distribution,
        parameter_names=tuple(engine._all_parameter_names()),
        parameters=parameters,
        calibration_nll=-float(math.fsum(map(float, calibration_replay.log_density))),
        validation_nll=validation_nll,
        validation_mean_nll=validation_nll / len(validation),
        best_endpoint=best,
        endpoints=tuple(polished),
        calibration_replay=calibration_replay,
        full_replay=full_replay,
        remediation_details=tuple(details),
    )


def set_exact_zero_details(fit) -> None:
    global LAST_REMEDIATION_DETAILS
    LAST_REMEDIATION_DETAILS = {
        "Rule": "EXACT_ZERO_UNCHANGED_ORIGINAL_GATE",
        "Endpoint_Details": [],
        "Original_Valid_Endpoints": sum(item.valid for item in fit.endpoints),
        "Remediated_Valid_Endpoints": sum(item.valid for item in fit.endpoints),
    }
