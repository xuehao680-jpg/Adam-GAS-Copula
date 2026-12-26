"""Deterministic pre-observation Copula filtering and likelihood replay."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .dynamics import CopulaState, DynamicParameters, gas_adam_step, gas_step
from .families import CopulaFamily, log_density_and_score, transformed_parameter


@dataclass(frozen=True)
class CopulaFilterResult:
    states: np.ndarray
    dependence_parameters: np.ndarray
    log_densities: np.ndarray
    scores: np.ndarray
    model: str
    family: str

    def __post_init__(self) -> None:
        states = np.asarray(self.states, dtype=float)
        dependence = np.asarray(self.dependence_parameters, dtype=float)
        log_densities = np.asarray(self.log_densities, dtype=float)
        scores = np.asarray(self.scores, dtype=float)
        n = len(log_densities)
        if states.shape != (n + 1, 4):
            raise ValueError("state path must have n+1 rows and four columns")
        if dependence.shape != (n,) or scores.shape != (n,):
            raise ValueError("forecast arrays must have one row per PIT pair")
        if not all(
            np.isfinite(value).all() for value in (states, dependence, log_densities, scores)
        ):
            raise ValueError("filter result contains a non-finite value")
        for name, value in (
            ("states", states),
            ("dependence_parameters", dependence),
            ("log_densities", log_densities),
            ("scores", scores),
        ):
            owned = np.array(value, copy=True)
            owned.setflags(write=False)
            object.__setattr__(self, name, owned)

    @property
    def negative_log_likelihood(self) -> float:
        return float(-self.log_densities.sum())

    @property
    def terminal_state(self) -> CopulaState:
        g, m, v, step = self.states[-1]
        return CopulaState(float(g), float(m), float(v), int(step))


def filter_copula(
    pit_pairs: np.ndarray,
    family: CopulaFamily | str,
    model: str,
    initial_state: CopulaState,
    parameters: DynamicParameters | None = None,
    *,
    degrees_of_freedom: float = 8.0,
) -> CopulaFilterResult:
    """Filter PIT pairs under static, standard GAS, or GAS-Adam dynamics."""

    pairs = np.asarray(pit_pairs, dtype=float)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) < 1:
        raise ValueError("pit_pairs must be a nonempty n-by-2 array")
    if np.any(~np.isfinite(pairs)) or np.any((pairs <= 0.0) | (pairs >= 1.0)):
        raise ValueError("every PIT must lie strictly inside (0, 1)")
    family = CopulaFamily(family)
    model = str(model).lower()
    if model not in {"static", "gas", "gas_adam"}:
        raise ValueError("model must be static, gas, or gas_adam")
    if model == "static" and parameters is not None:
        raise ValueError("static Copula does not accept dynamic parameters")
    if model != "static" and parameters is None:
        raise ValueError("dynamic Copula requires parameters")

    n = len(pairs)
    states = np.empty((n + 1, 4), dtype=float)
    dependence = np.empty(n, dtype=float)
    log_densities = np.empty(n, dtype=float)
    scores = np.empty(n, dtype=float)
    state = initial_state
    states[0] = _state_row(state)

    for index, (u, v) in enumerate(pairs):
        # This forecast is recorded before the target pair enters the update.
        dependence[index] = transformed_parameter(family, state.g)
        log_densities[index], scores[index] = log_density_and_score(
            family,
            float(u),
            float(v),
            state.g,
            degrees_of_freedom=degrees_of_freedom,
        )
        if model == "gas":
            state = gas_step(state, scores[index], parameters)
        elif model == "gas_adam":
            state = gas_adam_step(state, scores[index], parameters)
        states[index + 1] = _state_row(state)

    result = CopulaFilterResult(
        states=states,
        dependence_parameters=dependence,
        log_densities=log_densities,
        scores=scores,
        model=model,
        family=family.value,
    )
    if not math.isfinite(result.negative_log_likelihood):
        raise FloatingPointError("Copula negative log likelihood is non-finite")
    return result


def _state_row(state: CopulaState) -> np.ndarray:
    return np.array([state.g, state.m, state.v, float(state.step)], dtype=float)


def filter_copula_numba(
    pit_pairs: np.ndarray,
    family: CopulaFamily | str,
    model: str,
    initial_state: CopulaState,
    parameters: DynamicParameters | None = None,
    *,
    degrees_of_freedom: float = 8.0,
) -> CopulaFilterResult:
    """Compiled-path filter, numerically equivalent to `filter_copula`.

    Uses the same input validation and output contract as the reference
    Python path; the recursion itself runs in the numba `_filter_kernel`.
    Agreement with the reference path is enforced by
    `tests/test_numba_kernels.py` (atol 1e-6).
    """
    pairs = np.asarray(pit_pairs, dtype=float)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) < 1:
        raise ValueError("pit_pairs must be a nonempty n-by-2 array")
    if np.any(~np.isfinite(pairs)) or np.any((pairs <= 0.0) | (pairs >= 1.0)):
        raise ValueError("every PIT must lie strictly inside (0, 1)")
    family = CopulaFamily(family)
    model = str(model).lower()
    if model not in {"static", "gas", "gas_adam"}:
        raise ValueError("model must be static, gas, or gas_adam")
    if model == "static" and parameters is not None:
        raise ValueError("static Copula does not accept dynamic parameters")
    if model != "static" and parameters is None:
        raise ValueError("dynamic Copula requires parameters")

    family_id = {"gaussian": 0, "student_t": 1, "clayton": 2}[family.value]
    model_id = {"static": 0, "gas": 1, "gas_adam": 2}[model]
    dof = 6.0 if family.value == "student_t" else 8.0
    if family.value == "student_t":
        dof = degrees_of_freedom
    if model == "static":
        omega, beta, gamma = 0.0, 0.0, 0.0
        g0, m0, v0 = initial_state.g, initial_state.m, initial_state.v
    else:
        omega, beta, gamma = parameters.omega, parameters.beta, parameters.gamma
        g0, m0, v0 = initial_state.g, initial_state.m, initial_state.v
    from . import numba_kernels  # local import keeps the reference path untouched

    states, dependence, log_densities, scores = numba_kernels._filter_kernel(
        family_id,
        model_id,
        pairs[:, 0],
        pairs[:, 1],
        omega,
        beta,
        gamma,
        dof,
        g0,
        m0,
        v0,
    )
    result = CopulaFilterResult(
        states=states,
        dependence_parameters=dependence,
        log_densities=log_densities,
        scores=scores,
        model=model,
        family=family.value,
    )
    if not math.isfinite(result.negative_log_likelihood):
        raise FloatingPointError("Copula negative log likelihood is non-finite")
    return result
