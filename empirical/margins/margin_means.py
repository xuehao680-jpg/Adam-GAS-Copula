"""Pre-observation conditional-mean paths for H19 margins."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from . import margin_mean_protocol


@dataclass(frozen=True)
class MeanParameters:
    specification: str
    intercept: float = 0.0
    ar1: float = 0.0

    def __post_init__(self) -> None:
        specification = str(self.specification).lower()
        intercept, ar1 = float(self.intercept), float(self.ar1)
        if specification not in margin_mean_protocol.SPECIFICATIONS:
            raise ValueError("unknown H19 mean specification")
        if not math.isfinite(intercept) or not math.isfinite(ar1):
            raise ValueError("mean parameters must be finite")
        if specification == "zero" and (intercept != 0.0 or ar1 != 0.0):
            raise ValueError("zero mean cannot contain parameters")
        if specification == "constant" and ar1 != 0.0:
            raise ValueError("constant mean cannot contain AR coefficient")
        if not (
            margin_mean_protocol.MEAN_INTERCEPT_BOUNDS[0]
            <= intercept
            <= margin_mean_protocol.MEAN_INTERCEPT_BOUNDS[1]
        ):
            raise ValueError("mean intercept outside frozen bounds")
        if not (margin_mean_protocol.AR1_BOUNDS[0] <= ar1 <= margin_mean_protocol.AR1_BOUNDS[1]):
            raise ValueError("AR coefficient outside frozen bounds")
        object.__setattr__(self, "specification", specification)
        object.__setattr__(self, "intercept", intercept)
        object.__setattr__(self, "ar1", ar1)


def conditional_mean_path(returns, parameters: MeanParameters) -> np.ndarray:
    values = np.asarray(returns, dtype=float)
    if values.ndim != 1 or len(values) < 1 or np.any(~np.isfinite(values)):
        raise ValueError("returns must be a finite one-dimensional path")
    if parameters.specification == "zero":
        return np.zeros(len(values))
    if parameters.specification == "constant":
        return np.full(len(values), parameters.intercept)
    means = np.empty(len(values))
    means[0] = parameters.intercept / (1.0 - parameters.ar1)
    means[1:] = parameters.intercept + parameters.ar1 * values[:-1]
    return means
