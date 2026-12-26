"""Frozen mean-specification contract for H19 exact-A1 remediation."""

from __future__ import annotations


PROTOCOL_ID = "h19_exact_a1_mean_remediation_v1"
SPECIFICATIONS = ("zero", "constant", "ar1")
CONSTANT_PARAMETER_ORDER = ("mean_intercept",)
AR1_PARAMETER_ORDER = ("mean_intercept", "ar1")
MEAN_INTERCEPT_BOUNDS = (-1.0, 1.0)
AR1_BOUNDS = (-0.95, 0.95)
AR1_INITIALIZATION = "parameter_implied_unconditional_mean"
INNOVATION_POLICY = "return_minus_preobservation_conditional_mean"
EVALUATION_ACCESS = "LOCKED"


def validate() -> None:
    assert SPECIFICATIONS == ("zero", "constant", "ar1")
    assert MEAN_INTERCEPT_BOUNDS[0] < 0.0 < MEAN_INTERCEPT_BOUNDS[1]
    assert -1.0 < AR1_BOUNDS[0] < AR1_BOUNDS[1] < 1.0
    assert EVALUATION_ACCESS == "LOCKED"


validate()
