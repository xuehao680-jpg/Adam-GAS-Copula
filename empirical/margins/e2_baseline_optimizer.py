"""Isolated E2 static and standard-GAS fitting adapter.

The adapter keeps the frozen Phase 1 optimizer untouched while enforcing the
Part E development boundary: only calibration PIT pairs enter optimization,
and the selected parameters are replayed once over the complete calibration
and validation path without a state reset.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any

import numpy as np

from . import optimizer, protocol
from .dynamics import CopulaState, DynamicParameters
from .families import CopulaFamily
from .forecasting import CopulaFilterResult, filter_copula
from .optimizer import FitTrial


@dataclass(frozen=True)
class E2BaselineFit:
    """Structured E2 cell result, including scientifically blocked cells."""

    family: str
    model: str
    degrees_of_freedom: float | None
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
        """Return JSON-compatible fit, endpoint, and replay records."""

        best = None if self.best_trial is None else _trial_record(self.best_trial)
        return {
            "fit": {
                "family": self.family,
                "model": self.model,
                "degrees_of_freedom": self.degrees_of_freedom,
                "calibration_size": self.calibration_size,
                "validation_size": self.validation_size,
                "status": self.status,
                "failure_flag": self.failure_flag,
                "best_trial": best,
                "endpoint_elapsed_seconds": list(self.endpoint_elapsed_seconds),
                "fit_elapsed_seconds": self.fit_elapsed_seconds,
            },
            "trials": [_trial_record(trial) for trial in self.trials],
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
) -> E2BaselineFit:
    """Fit one E2 baseline cell and continuously replay calibration plus validation.

    ``full_pit_pairs`` must begin with an exact copy of
    ``calibration_pit_pairs`` and must contain at least one validation row.
    This contract prevents validation observations from entering the frozen
    three-start optimizer and prevents a state reset at the split boundary.
    """

    fit_started = time.perf_counter()
    family_name, identity_df, computation_df = _family_identity(family, degrees_of_freedom)
    model_name, starts, bounds = _model_contract(model)
    calibration, full = _validated_paths(calibration_pit_pairs, full_pit_pairs)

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
            len(calibration),
            len(full) - len(calibration),
            "ALL_STARTS_FAILED",
            frozen_trials,
            tuple(endpoint_elapsed),
            max(0.0, time.perf_counter() - fit_started),
        )

    best = min(accepted, key=lambda trial: (trial.replay_nll, trial.start_id))
    if best.fitted is None:
        return _blocked_result(
            family_name,
            model_name,
            identity_df,
            len(calibration),
            len(full) - len(calibration),
            "BEST_ENDPOINT_MISSING_PARAMETERS",
            frozen_trials,
            tuple(endpoint_elapsed),
            max(0.0, time.perf_counter() - fit_started),
            best_trial=best,
        )

    try:
        full_replay = _replay_fitted(
            full,
            family_name,
            model_name,
            best.fitted,
            computation_df,
        )
        calibration_replay = _replay_prefix(full_replay, len(calibration))
    except Exception as exc:
        return _blocked_result(
            family_name,
            model_name,
            identity_df,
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
    if not math.isfinite(replay_error) or replay_error > replay_limit:
        return E2BaselineFit(
            family=family_name,
            model=model_name,
            degrees_of_freedom=identity_df,
            calibration_size=len(calibration),
            validation_size=len(full) - len(calibration),
            status="BLOCKED",
            failure_flag="FULL_REPLAY_CALIBRATION_MISMATCH",
            best_trial=best,
            trials=frozen_trials,
            calibration_replay=calibration_replay,
            full_replay=full_replay,
            endpoint_elapsed_seconds=tuple(endpoint_elapsed),
            fit_elapsed_seconds=max(0.0, time.perf_counter() - fit_started),
        )

    return E2BaselineFit(
        family=family_name,
        model=model_name,
        degrees_of_freedom=identity_df,
        calibration_size=len(calibration),
        validation_size=len(full) - len(calibration),
        status="PASS",
        failure_flag="OK",
        best_trial=best,
        trials=frozen_trials,
        calibration_replay=calibration_replay,
        full_replay=full_replay,
        endpoint_elapsed_seconds=tuple(endpoint_elapsed),
        fit_elapsed_seconds=max(0.0, time.perf_counter() - fit_started),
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
    """Run one frozen endpoint; the caller converts every exception to evidence."""

    return optimizer._fit_start(
        pairs,
        family,
        model,
        degrees_of_freedom,
        start_id,
        start,
        bounds,
    )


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


def _family_identity(
    family: CopulaFamily | str,
    degrees_of_freedom: float | None,
) -> tuple[str, float | None, float]:
    family_name = CopulaFamily(family).value
    if family_name == CopulaFamily.STUDENT_T.value:
        if degrees_of_freedom is None:
            raise ValueError("Student-t Copula requires a frozen degrees of freedom")
        value = float(degrees_of_freedom)
        if value not in protocol.STUDENT_T_DF_GRID:
            raise ValueError("Student-t Copula degrees of freedom is outside the frozen grid")
        return family_name, value, value
    if degrees_of_freedom is not None:
        raise ValueError("degrees_of_freedom must be None for non-Student families")
    return family_name, None, 8.0


def _model_contract(
    model: str,
) -> tuple[
    str,
    tuple[tuple[float, ...], ...],
    tuple[tuple[float, float], ...],
]:
    model_name = str(model).lower()
    if model_name == "static":
        starts = tuple((float(value),) for value in protocol.STATIC_STARTS)
        return model_name, starts, protocol.STATIC_BOUNDS
    if model_name == "gas":
        return model_name, protocol.DYNAMIC_STARTS, protocol.DYNAMIC_BOUNDS
    raise ValueError("E2 model must be static or gas")


def _validated_paths(
    calibration_pit_pairs: np.ndarray,
    full_pit_pairs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    calibration = _pit_array("calibration_pit_pairs", calibration_pit_pairs)
    full = _pit_array("full_pit_pairs", full_pit_pairs)
    if len(full) <= len(calibration):
        raise ValueError("full_pit_pairs must include at least one validation row")
    if not np.array_equal(full[: len(calibration)], calibration):
        raise ValueError("full_pit_pairs must begin with the exact calibration path")
    return calibration, full


def _pit_array(name: str, values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=float, copy=True, order="C")
    if result.ndim != 2 or result.shape[1] != 2 or len(result) < 1:
        raise ValueError(f"{name} must be a nonempty n-by-2 array")
    if np.any(~np.isfinite(result)) or np.any((result <= 0.0) | (result >= 1.0)):
        raise ValueError(f"every value in {name} must lie strictly inside (0, 1)")
    result.setflags(write=False)
    return result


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


def _replay_prefix(
    replay: CopulaFilterResult,
    length: int,
) -> CopulaFilterResult:
    return CopulaFilterResult(
        states=replay.states[: length + 1],
        dependence_parameters=replay.dependence_parameters[:length],
        log_densities=replay.log_densities[:length],
        scores=replay.scores[:length],
        model=replay.model,
        family=replay.family,
    )


def _trial_record(trial: FitTrial) -> dict[str, Any]:
    return asdict(trial)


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
