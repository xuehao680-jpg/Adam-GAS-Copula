"""Independent exact and legacy A1 marginal-filter contracts for H19.

The public parameter order is always ``(omega, beta, gamma, delta)``. Legacy
storage order is accepted only by the explicit conversion constructor.
Forecast variance and PIT at index ``t`` are computed before return ``t`` is
assimilated.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import numpy as np

from . import protocol
from .marginal_pit import standardized_cdf


class NumericalFailure(RuntimeError):
    """A finite input caused a state-domain or numerical failure."""


class MarginConvention(str, Enum):
    EXACT_A1 = "exact_a1"
    LEGACY_H5_A1 = "legacy_h5_a1"


@dataclass(frozen=True)
class MarginParameters:
    """Canonical A1 parameter vector in omega, beta, gamma, delta order."""

    omega: float
    beta: float
    gamma: float
    delta: float

    def __post_init__(self) -> None:
        values = tuple(float(value) for value in (self.omega, self.beta, self.gamma, self.delta))
        if not all(math.isfinite(value) for value in values):
            raise ValueError("margin parameters must be finite")
        omega, beta, gamma, delta = values
        if not -10.0 <= omega <= 10.0:
            raise ValueError("omega must be in [-10, 10]")
        if not 0.0 <= beta <= 0.999:
            raise ValueError("beta must be in [0, 0.999]")
        if not 1e-8 <= gamma <= 5.0:
            raise ValueError("gamma must be in [1e-8, 5]")
        if not 0.0 <= delta <= 5.0:
            raise ValueError("delta must be in [0, 5]")
        for name, value in zip(protocol.CANONICAL_MARGIN_PARAMETER_ORDER, values, strict=True):
            object.__setattr__(self, name, value)

    @classmethod
    def from_canonical(cls, values) -> "MarginParameters":
        values = tuple(float(value) for value in values)
        if len(values) != 4:
            raise ValueError("canonical A1 vector must have four entries")
        return cls(*values)

    @classmethod
    def from_legacy_storage(cls, values) -> "MarginParameters":
        """Convert H5/H8 storage order (omega, gamma, beta, delta)."""

        values = tuple(float(value) for value in values)
        if len(values) != 4:
            raise ValueError("legacy A1 vector must have four entries")
        omega, gamma, beta, delta = values
        return cls(omega, beta, gamma, delta)

    def canonical_vector(self) -> tuple[float, float, float, float]:
        return self.omega, self.beta, self.gamma, self.delta

    def legacy_storage_vector(self) -> tuple[float, float, float, float]:
        return self.omega, self.gamma, self.beta, self.delta


@dataclass(frozen=True)
class MarginState:
    f: float
    m: float = 0.0
    v: float = 0.0
    step: int = 0


@dataclass(frozen=True)
class MarginFilterResult:
    convention: str
    distribution: str
    shape: float
    conditional_mean: np.ndarray
    log_variance: np.ndarray
    forecast_variance: np.ndarray
    standardized_residual: np.ndarray
    pit: np.ndarray
    log_density: np.ndarray
    terminal_state: MarginState
    score_cap_hits: int
    leverage_cap_hits: int
    state_boundary_hits: int

    def __post_init__(self) -> None:
        names = (
            "conditional_mean",
            "log_variance",
            "forecast_variance",
            "standardized_residual",
            "pit",
            "log_density",
        )
        length = len(np.asarray(getattr(self, names[0])))
        if length < 1:
            raise ValueError("margin result must contain at least one observation")
        for name in names:
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (length,) or np.any(~np.isfinite(value)):
                raise ValueError(f"{name} must be a finite one-dimensional path")
            owned = np.array(value, copy=True)
            owned.setflags(write=False)
            object.__setattr__(self, name, owned)
        if np.any(self.forecast_variance <= 0.0):
            raise ValueError("forecast variance must be positive")
        if np.any((self.pit <= 0.0) | (self.pit >= 1.0)):
            raise ValueError("PIT path must lie strictly inside (0, 1)")

    @property
    def negative_log_likelihood(self) -> float:
        return -float(math.fsum(map(float, self.log_density)))


def filter_margin(
    returns,
    parameters: MarginParameters,
    convention: MarginConvention | str,
    *,
    distribution: str = "normal",
    shape: float = 0.0,
    conditional_mean=None,
) -> MarginFilterResult:
    """Replay one A1 margin without importing any earlier experiment package."""

    values = np.asarray(returns, dtype=float)
    if values.ndim != 1 or len(values) < 1 or np.any(~np.isfinite(values)):
        raise ValueError("returns must be a nonempty finite one-dimensional path")
    means = (
        np.zeros(len(values))
        if conditional_mean is None
        else np.asarray(conditional_mean, dtype=float)
    )
    if means.shape != values.shape or np.any(~np.isfinite(means)):
        raise ValueError("conditional mean must match the finite return path")
    convention = MarginConvention(convention)
    distribution, shape = _validate_distribution(distribution, shape)
    if parameters.beta >= 1.0:
        raise NumericalFailure("A1 fixed point is undefined")

    state_hits = 0
    initial = parameters.omega / (1.0 - parameters.beta)
    if convention is MarginConvention.EXACT_A1:
        f = _hard_state(initial)
    else:
        f, hit = _project_state(initial)
        state_hits += hit
    state = MarginState(f)

    n = len(values)
    states = np.empty(n)
    variances = np.empty(n)
    residuals = np.empty(n)
    log_density = np.empty(n)
    score_hits = leverage_hits = 0

    for index, observation in enumerate(values):
        innovation = float(observation - means[index])
        states[index] = state.f
        exp_f = math.exp(state.f)
        variance = (
            exp_f if convention is MarginConvention.EXACT_A1 else exp_f + protocol.MARGIN_EPSILON
        )
        variances[index] = variance
        residuals[index] = innovation / math.sqrt(variance)
        log_density[index], raw_score = _logpdf_score_from_variance(
            innovation, variance, distribution, shape
        )
        score = float(np.clip(raw_score, -protocol.MARGIN_SCORE_CLIP, protocol.MARGIN_SCORE_CLIP))
        score_hits += int(score != raw_score)

        step = state.step + 1
        moment = protocol.MARGIN_ADAM_BETA1 * state.m + (1.0 - protocol.MARGIN_ADAM_BETA1) * score
        second = (
            protocol.MARGIN_ADAM_BETA2 * state.v
            + (1.0 - protocol.MARGIN_ADAM_BETA2) * score * score
        )
        corrected_moment = moment / (1.0 - protocol.MARGIN_ADAM_BETA1**step)
        corrected_second = second / (1.0 - protocol.MARGIN_ADAM_BETA2**step)
        if convention is MarginConvention.EXACT_A1:
            leverage_raw = max(-innovation / math.sqrt(exp_f), 0.0)
        else:
            leverage_raw = max(
                -innovation / (math.sqrt(exp_f) + protocol.MARGIN_EPSILON),
                0.0,
            )
        leverage = min(leverage_raw, protocol.MARGIN_LEVERAGE_CLIP)
        leverage_hits += int(leverage != leverage_raw)
        next_f = (
            parameters.omega
            + parameters.beta * state.f
            + parameters.gamma
            * corrected_moment
            / (math.sqrt(corrected_second) + protocol.MARGIN_EPSILON)
            + parameters.delta * leverage
        )
        if convention is MarginConvention.EXACT_A1:
            next_f = _hard_state(next_f)
        else:
            next_f, hit = _project_state(next_f)
            state_hits += hit
        state = MarginState(next_f, moment, second, step)

    pits = standardized_cdf(residuals, distribution, shape)
    return MarginFilterResult(
        convention=convention.value,
        distribution=distribution,
        shape=shape,
        conditional_mean=means,
        log_variance=states,
        forecast_variance=variances,
        standardized_residual=residuals,
        pit=pits,
        log_density=log_density,
        terminal_state=state,
        score_cap_hits=score_hits,
        leverage_cap_hits=leverage_hits,
        state_boundary_hits=state_hits,
    )


def _validate_distribution(distribution: str, shape: float) -> tuple[str, float]:
    distribution = str(distribution).lower()
    shape = float(shape)
    if distribution == "normal" and shape == 0.0:
        return distribution, shape
    if distribution == "t" and 2.05 <= shape <= 300.0:
        return distribution, shape
    if distribution == "ged" and 1.05 <= shape <= 10.0:
        return distribution, shape
    raise ValueError("invalid distribution or shape")


def _logpdf_score_from_variance(
    observation: float,
    variance: float,
    distribution: str,
    shape: float,
) -> tuple[float, float]:
    scaled_square = observation * observation / variance
    if distribution == "normal":
        return (
            -0.5 * (math.log(2.0 * math.pi * variance) + scaled_square),
            0.5 * (scaled_square - 1.0),
        )
    if distribution == "t":
        logpdf = (
            math.lgamma((shape + 1.0) / 2.0)
            - math.lgamma(shape / 2.0)
            - 0.5 * math.log(math.pi * (shape - 2.0) * variance)
            - 0.5 * (shape + 1.0) * math.log1p(scaled_square / (shape - 2.0))
        )
        score = 0.5 * ((shape + 1.0) * scaled_square / (shape - 2.0 + scaled_square) - 1.0)
        return logpdf, score
    scale = math.exp(0.5 * (math.lgamma(1.0 / shape) - math.lgamma(3.0 / shape)))
    standardized = abs(observation) / (math.sqrt(variance) * scale)
    logpdf = (
        math.log(shape)
        - math.log(2.0)
        - math.log(scale)
        - 0.5 * math.log(variance)
        - math.lgamma(1.0 / shape)
        - standardized**shape
    )
    return logpdf, -0.5 + 0.5 * shape * standardized**shape


def _hard_state(value: float) -> float:
    value = float(value)
    if (
        not math.isfinite(value)
        or value < protocol.MARGIN_STATE_MIN
        or value > protocol.MARGIN_STATE_MAX
    ):
        raise NumericalFailure("exact A1 state outside frozen domain")
    return value


def _project_state(value: float) -> tuple[float, int]:
    value = float(value)
    if not math.isfinite(value):
        raise NumericalFailure("legacy A1 state is non-finite")
    projected = float(np.clip(value, protocol.MARGIN_STATE_MIN, protocol.MARGIN_STATE_MAX))
    return projected, int(projected != value)
