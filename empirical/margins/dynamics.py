"""Pure one-step dynamics for standard GAS and GAS-Adam Copula states."""

from __future__ import annotations

from dataclasses import dataclass
import math

from . import protocol


def _finite(name: str, value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class DynamicParameters:
    omega: float
    beta: float
    gamma: float

    def __post_init__(self) -> None:
        omega = _finite("omega", self.omega)
        beta = _finite("beta", self.beta)
        gamma = _finite("gamma", self.gamma)
        if not -0.999 <= beta <= 0.999:
            raise ValueError("beta must be in [-0.999, 0.999]")
        if not 0.0 <= gamma <= 5.0:
            raise ValueError("gamma must be in [0, 5]")
        object.__setattr__(self, "omega", omega)
        object.__setattr__(self, "beta", beta)
        object.__setattr__(self, "gamma", gamma)


@dataclass(frozen=True)
class CopulaState:
    """State available before the PIT pair for the current date is observed."""

    g: float
    m: float = 0.0
    v: float = 0.0
    step: int = 0

    def __post_init__(self) -> None:
        g = _finite("g", self.g)
        m = _finite("m", self.m)
        v = _finite("v", self.v)
        if not protocol.STATE_MIN <= g <= protocol.STATE_MAX:
            raise ValueError("g is outside the frozen state domain")
        if v < 0.0:
            raise ValueError("v must be non-negative")
        if isinstance(self.step, bool) or int(self.step) != self.step or self.step < 0:
            raise ValueError("step must be a non-negative integer")
        object.__setattr__(self, "g", g)
        object.__setattr__(self, "m", m)
        object.__setattr__(self, "v", v)
        object.__setattr__(self, "step", int(self.step))


def _next_g(value: float) -> float:
    if not math.isfinite(value) or not protocol.STATE_MIN <= value <= protocol.STATE_MAX:
        raise FloatingPointError("Copula transition left the frozen state domain")
    return float(value)


def gas_step(
    state: CopulaState,
    score: float,
    parameters: DynamicParameters,
) -> CopulaState:
    """Absorb the current score after its forecast was evaluated."""

    score = _finite("score", score)
    next_g = _next_g(parameters.omega + parameters.beta * state.g + parameters.gamma * score)
    return CopulaState(next_g, state.m, state.v, state.step + 1)


def gas_adam_step(
    state: CopulaState,
    score: float,
    parameters: DynamicParameters,
) -> CopulaState:
    """Absorb one score using a frozen Adam-normalized innovation."""

    score = max(
        -protocol.SCORE_CLIP,
        min(protocol.SCORE_CLIP, _finite("score", score)),
    )
    step = state.step + 1
    moment = protocol.ADAM_BETA1 * state.m + (1.0 - protocol.ADAM_BETA1) * score
    second = protocol.ADAM_BETA2 * state.v + (1.0 - protocol.ADAM_BETA2) * score * score
    corrected_moment = moment / (1.0 - protocol.ADAM_BETA1**step)
    corrected_second = second / (1.0 - protocol.ADAM_BETA2**step)
    innovation = corrected_moment / (math.sqrt(corrected_second) + protocol.ADAM_EPSILON)
    next_g = _next_g(parameters.omega + parameters.beta * state.g + parameters.gamma * innovation)
    return CopulaState(next_g, moment, second, step)
