"""E2 v3 baseline optimizer with machine-precision endpoint selection.

Version 3 retains the v2 models, starts, budgets, solver options, parameter
bounds, replay, KKT, and state-boundary gates.  It changes only the selection
of a best valid endpoint: NLLs within the frozen tolerance around the strict
global minimum are tied and the lowest start ID wins.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any

import numpy as np

from . import optimizer, protocol
from .dynamics import CopulaState, DynamicParameters
from .e2_baseline_optimizer import (
    _family_identity,
    _replay_prefix,
    _validated_paths,
)
from .e2_endpoint_selection_v3 import select_best_endpoint
from .families import CopulaFamily
from .forecasting import CopulaFilterResult, filter_copula
from .optimizer import FitTrial


DYNAMIC_START_SUFFIXES = (
    (0.80, 0.05),
    (0.90, 0.10),
    (0.60, 0.20),
)


@dataclass(frozen=True)
class E2BaselineFit:
    """Structured v3 cell result, including its calibration-only anchor."""

    family: str
    model: str
    degrees_of_freedom: float | None
    dynamic_initial_state: float | None
    calibration_size: int
    validation_size: int
    status: str
    failure_flag: str
    best_trial: FitTrial | None
    trials: tuple[FitTrial, ...]
    calibration_replay: CopulaFilterResult | None
    full_replay: CopulaFilterResult | None
    endpoint_elapsed_seconds: tuple[float, ...]
    fit_elapsed_seconds: float

    @property
    def valid(self) -> bool:
        return self.status == "PASS"

    def to_serializable(self) -> dict[str, Any]:
        best = None if self.best_trial is None else asdict(self.best_trial)
        return {
            "fit": {
                "family": self.family,
                "model": self.model,
                "degrees_of_freedom": self.degrees_of_freedom,
                "dynamic_initial_state": self.dynamic_initial_state,
                "calibration_size": self.calibration_size,
                "validation_size": self.validation_size,
                "status": self.status,
                "failure_flag": self.failure_flag,
                "best_trial": best,
                "endpoint_elapsed_seconds": list(self.endpoint_elapsed_seconds),
                "fit_elapsed_seconds": self.fit_elapsed_seconds,
            },
            "trials": [asdict(trial) for trial in self.trials],
            "calibration_replay": _replay_record(self.calibration_replay),
            "full_replay": _replay_record(self.full_replay),
        }


def fit_e2_cell(
    calibration_pit_pairs: np.ndarray,
    full_pit_pairs: np.ndarray,
    family: CopulaFamily | str,
    model: str,
    *,
    degrees_of_freedom: float | None = None,
    dynamic_initial_state: float | None = None,
) -> E2BaselineFit:
    """Fit one E2 cell without allowing validation data to affect its starts.

    For ``model="gas"``, ``dynamic_initial_state`` is mandatory and must be
    the selected state from the paired static fit on ``calibration_pit_pairs``.
    A missing or invalid anchor produces three structured, unrun endpoints and
    a blocked cell instead of silently falling back to an arbitrary state.
    """

    fit_started = time.perf_counter()
    family_name, identity_df, computation_df = _family_identity(family, degrees_of_freedom)
    model_name = str(model).lower()
    if model_name not in {"static", "gas"}:
        raise ValueError("E2 model must be static or gas")
    calibration, full = _validated_paths(calibration_pit_pairs, full_pit_pairs)

    if model_name == "static":
        starts = tuple((float(value),) for value in protocol.STATIC_STARTS)
        bounds = protocol.STATIC_BOUNDS
        anchor = None
    else:
        anchor, anchor_detail = _validated_static_anchor(dynamic_initial_state)
        if anchor_detail is not None:
            trials = _unrun_anchor_trials(anchor_detail)
            return _blocked_result(
                family_name,
                model_name,
                identity_df,
                None,
                len(calibration),
                len(full) - len(calibration),
                "STATIC_INITIALIZATION_BLOCKED",
                trials,
                (0.0, 0.0, 0.0),
                max(0.0, time.perf_counter() - fit_started),
            )
        starts = _dynamic_starts(anchor)
        bounds = protocol.DYNAMIC_BOUNDS

    trials: list[FitTrial] = []
    endpoint_elapsed: list[float] = []
    for start_id, start in enumerate(starts):
        endpoint_started = time.perf_counter()
        try:
            trial = _fit_endpoint(
                calibration,
                family_name,
                model_name,
                computation_df,
                start_id,
                start,
                bounds,
            )
            if not isinstance(trial, FitTrial):
                raise TypeError("endpoint fitter did not return FitTrial")
        except Exception as exc:
            trial = _exception_trial(start_id, start, exc)
        trials.append(trial)
        endpoint_elapsed.append(max(0.0, time.perf_counter() - endpoint_started))

    frozen_trials = tuple(trials)
    accepted = [trial for trial in frozen_trials if trial.valid]
    if not accepted:
        return _blocked_result(
            family_name,
            model_name,
            identity_df,
            anchor,
            len(calibration),
            len(full) - len(calibration),
            "ALL_STARTS_FAILED",
            frozen_trials,
            tuple(endpoint_elapsed),
            max(0.0, time.perf_counter() - fit_started),
        )

    best = select_best_endpoint(
        accepted,
        nll_getter=lambda trial: trial.replay_nll,
        start_id_getter=lambda trial: trial.start_id,
    )
    if best is None:
        return _blocked_result(
            family_name,
            model_name,
            identity_df,
            anchor,
            len(calibration),
            len(full) - len(calibration),
            "ALL_STARTS_FAILED",
            frozen_trials,
            tuple(endpoint_elapsed),
            max(0.0, time.perf_counter() - fit_started),
        )
    if best.fitted is None:
        return _blocked_result(
            family_name,
            model_name,
            identity_df,
            anchor,
            len(calibration),
            len(full) - len(calibration),
            "BEST_ENDPOINT_MISSING_PARAMETERS",
            frozen_trials,
            tuple(endpoint_elapsed),
            max(0.0, time.perf_counter() - fit_started),
            best_trial=best,
        )

    try:
        full_replay = _replay_fitted(full, family_name, model_name, best.fitted, computation_df)
        calibration_replay = _replay_prefix(full_replay, len(calibration))
    except Exception as exc:
        return _blocked_result(
            family_name,
            model_name,
            identity_df,
            anchor,
            len(calibration),
            len(full) - len(calibration),
            f"FULL_REPLAY_EXCEPTION:{type(exc).__name__}:{exc}",
            frozen_trials,
            tuple(endpoint_elapsed),
            max(0.0, time.perf_counter() - fit_started),
            best_trial=best,
        )

    replay_error = abs(calibration_replay.negative_log_likelihood - float(best.replay_nll))
    replay_limit = protocol.REPLAY_TOLERANCE * (
        1.0 + abs(calibration_replay.negative_log_likelihood)
    )
    status = "PASS"
    failure_flag = "OK"
    if not math.isfinite(replay_error) or replay_error > replay_limit:
        status = "BLOCKED"
        failure_flag = "FULL_REPLAY_CALIBRATION_MISMATCH"

    return E2BaselineFit(
        family=family_name,
        model=model_name,
        degrees_of_freedom=identity_df,
        dynamic_initial_state=anchor,
        calibration_size=len(calibration),
        validation_size=len(full) - len(calibration),
        status=status,
        failure_flag=failure_flag,
        best_trial=best,
        trials=frozen_trials,
        calibration_replay=calibration_replay,
        full_replay=full_replay,
        endpoint_elapsed_seconds=tuple(endpoint_elapsed),
        fit_elapsed_seconds=max(0.0, time.perf_counter() - fit_started),
    )


def _dynamic_starts(dynamic_initial_state: float) -> tuple[tuple[float, ...], ...]:
    """Build the exact uniform three-start budget from one static anchor."""

    anchor = float(dynamic_initial_state)
    return tuple((anchor, beta, gamma) for beta, gamma in DYNAMIC_START_SUFFIXES)


def _validated_static_anchor(value: float | None) -> tuple[float | None, str | None]:
    if value is None:
        return None, "CALIBRATION_STATIC_ANCHOR_MISSING"
    if isinstance(value, (bool, np.bool_)):
        return None, "CALIBRATION_STATIC_ANCHOR_INVALID"
    try:
        anchor = float(value)
    except (TypeError, ValueError, OverflowError):
        return None, "CALIBRATION_STATIC_ANCHOR_INVALID"
    lower, upper = protocol.DYNAMIC_BOUNDS[0]
    if not math.isfinite(anchor) or not lower <= anchor <= upper:
        return None, "CALIBRATION_STATIC_ANCHOR_INVALID"
    return anchor, None


def _unrun_anchor_trials(detail: str) -> tuple[FitTrial, ...]:
    """Retain the three endpoint slots without pretending they were optimized."""

    return tuple(
        FitTrial(
            start_id=start_id,
            start=(0.0, beta, gamma),
            fitted=None,
            optimizer_success=False,
            optimizer_message=f"endpoint not run: {detail}",
            objective=protocol.OBJECTIVE_SENTINEL,
            replay_nll=protocol.OBJECTIVE_SENTINEL,
            replay_error=protocol.OBJECTIVE_SENTINEL,
            projected_gradient_norm=protocol.OBJECTIVE_SENTINEL,
            state_boundary_distance=0.0,
            valid=False,
            failure_flag="STATIC_INITIALIZATION_BLOCKED",
        )
        for start_id, (beta, gamma) in enumerate(DYNAMIC_START_SUFFIXES)
    )


def _fit_endpoint(
    pairs: np.ndarray,
    family: str,
    model: str,
    degrees_of_freedom: float,
    start_id: int,
    start: tuple[float, ...],
    bounds: tuple[tuple[float, float], ...],
) -> FitTrial:
    """Delegate unchanged numerical gates to the frozen Phase 1 optimizer."""

    return optimizer._fit_start(pairs, family, model, degrees_of_freedom, start_id, start, bounds)


def _replay_fitted(
    pairs: np.ndarray,
    family: str,
    model: str,
    fitted: tuple[float, ...],
    degrees_of_freedom: float,
) -> CopulaFilterResult:
    values = np.asarray(fitted, dtype=float)
    if model == "static":
        if values.shape != (1,):
            raise ValueError("static parameter vector must contain one state")
        return filter_copula(
            pairs,
            family,
            model,
            CopulaState(float(values[0])),
            degrees_of_freedom=degrees_of_freedom,
        )
    if values.shape != (3,):
        raise ValueError("standard GAS parameter vector must contain long_run_state, beta, gamma")
    long_run_state, beta, gamma = (float(value) for value in values)
    parameters = DynamicParameters(
        omega=(1.0 - beta) * long_run_state,
        beta=beta,
        gamma=gamma,
    )
    return filter_copula(
        pairs,
        family,
        model,
        CopulaState(long_run_state),
        parameters,
        degrees_of_freedom=degrees_of_freedom,
    )


def _exception_trial(
    start_id: int,
    start: tuple[float, ...],
    exc: Exception,
) -> FitTrial:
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
        failure_flag="ENDPOINT_EXCEPTION",
    )


def _blocked_result(
    family: str,
    model: str,
    degrees_of_freedom: float | None,
    dynamic_initial_state: float | None,
    calibration_size: int,
    validation_size: int,
    failure_flag: str,
    trials: tuple[FitTrial, ...],
    endpoint_elapsed_seconds: tuple[float, ...],
    fit_elapsed_seconds: float,
    *,
    best_trial: FitTrial | None = None,
) -> E2BaselineFit:
    return E2BaselineFit(
        family=family,
        model=model,
        degrees_of_freedom=degrees_of_freedom,
        dynamic_initial_state=dynamic_initial_state,
        calibration_size=calibration_size,
        validation_size=validation_size,
        status="BLOCKED",
        failure_flag=failure_flag,
        best_trial=best_trial,
        trials=trials,
        calibration_replay=None,
        full_replay=None,
        endpoint_elapsed_seconds=endpoint_elapsed_seconds,
        fit_elapsed_seconds=fit_elapsed_seconds,
    )


def _replay_record(replay: CopulaFilterResult | None) -> dict[str, Any] | None:
    if replay is None:
        return None
    return {
        "model": replay.model,
        "family": replay.family,
        "negative_log_likelihood": replay.negative_log_likelihood,
        "states": replay.states.tolist(),
        "dependence_parameters": replay.dependence_parameters.tolist(),
        "log_densities": replay.log_densities.tolist(),
        "scores": replay.scores.tolist(),
    }


__all__ = [
    "DYNAMIC_START_SUFFIXES",
    "E2BaselineFit",
    "fit_e2_cell",
]
