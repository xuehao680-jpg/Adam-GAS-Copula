"""Bivariate Copula log densities and scores on an unconstrained state."""

from __future__ import annotations

from enum import Enum
import math

from scipy.special import expit, gammaln
from scipy.stats import norm, t

from . import protocol


class CopulaFamily(str, Enum):
    GAUSSIAN = "gaussian"
    STUDENT_T = "student_t"
    CLAYTON = "clayton"


def _finite(name: str, value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _pit(value: float) -> float:
    value = _finite("PIT", value)
    if not 0.0 < value < 1.0:
        raise ValueError("PIT must lie strictly inside (0, 1)")
    return min(max(value, protocol.PIT_EPSILON), 1.0 - protocol.PIT_EPSILON)


def _rho(state: float) -> tuple[float, float]:
    state = _finite("state", state)
    tangent = math.tanh(state)
    rho = protocol.RHO_LIMIT * tangent
    derivative = protocol.RHO_LIMIT * (1.0 - tangent * tangent)
    return rho, derivative


def _softplus(value: float) -> float:
    if value > 0.0:
        return value + math.log1p(math.exp(-value))
    return math.log1p(math.exp(value))


def _clayton_theta(state: float) -> tuple[float, float]:
    state = _finite("state", state)
    return protocol.CLAYTON_THETA_MIN + _softplus(state), float(expit(state))


def transformed_parameter(family: CopulaFamily | str, state: float) -> float:
    """Map the unconstrained state to the family dependence parameter."""

    family = CopulaFamily(family)
    if family in {CopulaFamily.GAUSSIAN, CopulaFamily.STUDENT_T}:
        return _rho(state)[0]
    return _clayton_theta(state)[0]


def conditional_cdf_v_given_u(
    family: CopulaFamily | str,
    v: float,
    u: float,
    state: float,
    *,
    degrees_of_freedom: float = 8.0,
) -> float:
    """Evaluate P(V <= v | U = u) under one fitted Copula state."""

    family = CopulaFamily(family)
    u, v = _pit(u), _pit(v)
    if family is CopulaFamily.GAUSSIAN:
        rho, _ = _rho(state)
        x, y = float(norm.ppf(u)), float(norm.ppf(v))
        value = norm.cdf((y - rho * x) / math.sqrt(1.0 - rho * rho))
    elif family is CopulaFamily.STUDENT_T:
        nu = _student_df(degrees_of_freedom)
        rho, _ = _rho(state)
        x, y = float(t.ppf(u, nu)), float(t.ppf(v, nu))
        scale = math.sqrt((nu + x * x) * (1.0 - rho * rho) / (nu + 1.0))
        value = t.cdf((y - rho * x) / scale, nu + 1.0)
    else:
        theta, _ = _clayton_theta(state)
        aggregate = u ** (-theta) + v ** (-theta) - 1.0
        value = u ** (-theta - 1.0) * aggregate ** (-1.0 / theta - 1.0)
    if not math.isfinite(value):
        raise FloatingPointError("conditional Copula CDF is non-finite")
    return float(min(max(value, protocol.PIT_EPSILON), 1.0 - protocol.PIT_EPSILON))


def conditional_ppf_v_given_u(
    family: CopulaFamily | str,
    probability: float,
    u: float,
    state: float,
    *,
    degrees_of_freedom: float = 8.0,
) -> float:
    """Invert P(V <= v | U = u) with respect to v."""

    family = CopulaFamily(family)
    probability, u = _pit(probability), _pit(u)
    if family is CopulaFamily.GAUSSIAN:
        rho, _ = _rho(state)
        x = float(norm.ppf(u))
        y = rho * x + math.sqrt(1.0 - rho * rho) * float(norm.ppf(probability))
        value = norm.cdf(y)
    elif family is CopulaFamily.STUDENT_T:
        nu = _student_df(degrees_of_freedom)
        rho, _ = _rho(state)
        x = float(t.ppf(u, nu))
        scale = math.sqrt((nu + x * x) * (1.0 - rho * rho) / (nu + 1.0))
        y = rho * x + scale * float(t.ppf(probability, nu + 1.0))
        value = t.cdf(y, nu)
    else:
        theta, _ = _clayton_theta(state)
        aggregate = (probability * u ** (theta + 1.0)) ** (-theta / (theta + 1.0))
        inside = aggregate - u ** (-theta) + 1.0
        if inside <= 0.0:
            raise FloatingPointError("Clayton conditional inverse left its domain")
        value = inside ** (-1.0 / theta)
    if not math.isfinite(value):
        raise FloatingPointError("conditional Copula inverse is non-finite")
    return float(min(max(value, protocol.PIT_EPSILON), 1.0 - protocol.PIT_EPSILON))


def log_density_and_score(
    family: CopulaFamily | str,
    u: float,
    v: float,
    state: float,
    *,
    degrees_of_freedom: float = 8.0,
) -> tuple[float, float]:
    """Return log copula density and d log(c) / d state."""

    family = CopulaFamily(family)
    u, v = _pit(u), _pit(v)
    if family is CopulaFamily.GAUSSIAN:
        return _elliptical(u, v, state, None)
    if family is CopulaFamily.STUDENT_T:
        nu = _student_df(degrees_of_freedom)
        return _elliptical(u, v, state, nu)
    return _clayton(u, v, state)


def _student_df(value: float) -> float:
    value = _finite("degrees_of_freedom", value)
    if value <= 2.0:
        raise ValueError("Student-t degrees of freedom must exceed two")
    return value


def _elliptical(
    u: float,
    v: float,
    state: float,
    nu: float | None,
) -> tuple[float, float]:
    rho, drho = _rho(state)
    denominator = 1.0 - rho * rho
    if nu is None:
        x, y = float(norm.ppf(u)), float(norm.ppf(v))
    else:
        x, y = float(t.ppf(u, nu)), float(t.ppf(v, nu))
    numerator = x * x - 2.0 * rho * x * y + y * y
    quadratic = numerator / denominator
    d_quadratic = (-2.0 * x * y * denominator + 2.0 * rho * numerator) / (denominator * denominator)

    if nu is None:
        log_density = -0.5 * math.log(denominator) - 0.5 * quadratic + 0.5 * (x * x + y * y)
        derivative_rho = rho / denominator - 0.5 * d_quadratic
    else:
        log_joint_constant = (
            gammaln((nu + 2.0) / 2.0)
            - gammaln(nu / 2.0)
            - math.log(nu * math.pi)
            - 0.5 * math.log(denominator)
        )
        log_marginal_x = (
            gammaln((nu + 1.0) / 2.0)
            - gammaln(nu / 2.0)
            - 0.5 * math.log(nu * math.pi)
            - 0.5 * (nu + 1.0) * math.log1p(x * x / nu)
        )
        log_marginal_y = (
            gammaln((nu + 1.0) / 2.0)
            - gammaln(nu / 2.0)
            - 0.5 * math.log(nu * math.pi)
            - 0.5 * (nu + 1.0) * math.log1p(y * y / nu)
        )
        log_density = (
            log_joint_constant
            - 0.5 * (nu + 2.0) * math.log1p(quadratic / nu)
            - log_marginal_x
            - log_marginal_y
        )
        derivative_rho = rho / denominator - 0.5 * (nu + 2.0) * d_quadratic / (nu + quadratic)

    score = derivative_rho * drho
    if not math.isfinite(log_density) or not math.isfinite(score):
        raise FloatingPointError("elliptical copula produced a non-finite value")
    return float(log_density), float(score)


def _clayton(u: float, v: float, state: float) -> tuple[float, float]:
    theta, dtheta = _clayton_theta(state)
    log_u, log_v = math.log(u), math.log(v)
    u_power = math.exp(-theta * log_u)
    v_power = math.exp(-theta * log_v)
    aggregate = u_power + v_power - 1.0
    log_aggregate = math.log(aggregate)
    log_density = (
        math.log1p(theta) - (1.0 + theta) * (log_u + log_v) - (2.0 + 1.0 / theta) * log_aggregate
    )
    d_aggregate = -log_u * u_power - log_v * v_power
    derivative_theta = (
        1.0 / (1.0 + theta)
        - log_u
        - log_v
        + log_aggregate / (theta * theta)
        - (2.0 + 1.0 / theta) * d_aggregate / aggregate
    )
    score = derivative_theta * dtheta
    if not math.isfinite(log_density) or not math.isfinite(score):
        raise FloatingPointError("Clayton copula produced a non-finite value")
    return float(log_density), float(score)
