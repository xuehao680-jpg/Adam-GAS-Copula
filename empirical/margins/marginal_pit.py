"""PIT values under H19's independently specified innovation laws."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import gammainc, gammaincinv
from scipy.stats import norm, t

from . import protocol


def standardized_cdf(
    standardized_residual: float | np.ndarray,
    distribution: str,
    shape: float,
) -> np.ndarray:
    """Evaluate the H19 unit-variance Normal, Student-t, or GED CDF."""

    z = np.asarray(standardized_residual, dtype=float)
    if np.any(~np.isfinite(z)):
        raise ValueError("standardized residual must be finite")
    distribution = str(distribution).lower()
    shape = float(shape)
    if distribution == "normal":
        if shape != 0.0:
            raise ValueError("normal shape must equal zero")
        values = norm.cdf(z)
    elif distribution == "t":
        if not 2.05 <= shape <= 300.0:
            raise ValueError("Student-t shape is outside the H19 domain")
        scale = math.sqrt((shape - 2.0) / shape)
        values = t.cdf(z / scale, df=shape)
    elif distribution == "ged":
        if not 1.05 <= shape <= 10.0:
            raise ValueError("GED shape is outside the H19 domain")
        scale = math.exp(0.5 * (math.lgamma(1.0 / shape) - math.lgamma(3.0 / shape)))
        mass = 0.5 * gammainc(1.0 / shape, (np.abs(z) / scale) ** shape)
        values = 0.5 + np.sign(z) * mass
    else:
        raise ValueError("distribution must be normal, t, or ged")
    return np.clip(values, protocol.PIT_EPSILON, 1.0 - protocol.PIT_EPSILON)


def standardized_ppf(
    probability: float | np.ndarray,
    distribution: str,
    shape: float,
) -> np.ndarray:
    """Invert the frozen H19 standardized innovation CDF."""

    probability = np.asarray(probability, dtype=float)
    if np.any(~np.isfinite(probability)) or np.any((probability <= 0.0) | (probability >= 1.0)):
        raise ValueError("probability must lie strictly inside (0, 1)")
    probability = np.clip(probability, protocol.PIT_EPSILON, 1.0 - protocol.PIT_EPSILON)
    distribution = str(distribution).lower()
    shape = float(shape)
    if distribution == "normal":
        if shape != 0.0:
            raise ValueError("normal shape must equal zero")
        values = norm.ppf(probability)
    elif distribution == "t":
        if not 2.05 <= shape <= 300.0:
            raise ValueError("Student-t shape is outside the H19 domain")
        scale = math.sqrt((shape - 2.0) / shape)
        values = scale * t.ppf(probability, df=shape)
    elif distribution == "ged":
        if not 1.05 <= shape <= 10.0:
            raise ValueError("GED shape is outside the H19 domain")
        scale = math.exp(0.5 * (math.lgamma(1.0 / shape) - math.lgamma(3.0 / shape)))
        signed_mass = 2.0 * np.abs(probability - 0.5)
        magnitude = scale * gammaincinv(1.0 / shape, signed_mass) ** (1.0 / shape)
        values = np.sign(probability - 0.5) * magnitude
    else:
        raise ValueError("distribution must be normal, t, or ged")
    if np.any(~np.isfinite(values)):
        raise FloatingPointError("standardized inverse CDF is non-finite")
    return np.asarray(values, dtype=float)


def forecast_pit(
    returns: float | np.ndarray,
    forecast_variance: float | np.ndarray,
    distribution: str,
    shape: float,
) -> np.ndarray:
    """Convert a pre-observation variance forecast and return to a PIT."""

    returns = np.asarray(returns, dtype=float)
    variance = np.asarray(forecast_variance, dtype=float)
    if np.any(~np.isfinite(returns)):
        raise ValueError("return must be finite")
    if np.any(~np.isfinite(variance)) or np.any(variance <= 0.0):
        raise ValueError("forecast variance must be finite and positive")
    try:
        standardized = returns / np.sqrt(variance)
    except ValueError as exc:
        raise ValueError("return and forecast variance shapes are incompatible") from exc
    return standardized_cdf(standardized, distribution, shape)
