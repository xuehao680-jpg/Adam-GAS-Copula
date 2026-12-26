"""Frozen development contract for H19 GJR-GARCH and EGARCH margins."""

from __future__ import annotations


PROTOCOL_ID = "h19_robust_margin_development_v1"
FROZEN_DATE = "2026-07-30"
ENGINE = "arch"
ENGINE_VERSION = "8.0.0"
MODELS = ("gjr_garch", "egarch")
DISTRIBUTIONS = ("normal", "student_t", "ged")
MEAN_SPECIFICATION = "zero"
START_COUNT = 3
OPTIMIZER = "SLSQP"
OPTIMIZER_OPTIONS = {
    "maxiter": 2000,
    "ftol": 1e-10,
}
REPLAY_RELATIVE_TOLERANCE = 1e-9
KKT_DIRECTIONAL_TOLERANCE = 1e-2
ACTIVE_CONSTRAINT_TOLERANCE = 1e-6
MIN_FORECAST_VARIANCE = 1e-12
MIN_CALIBRATION_ROWS = 1000
MIN_VALIDATION_ROWS = 500
PIT_CLIP_BOUNDARY = 1e-10
SELECTION_METRIC = "validation_mean_negative_log_likelihood"
SELECTION_RULE = "lowest_nll_among_candidates_passing_all_calibration_gates"
EVIDENCE_STATUS = "DEVELOPMENT_ONLY"
EVALUATION_ACCESS = "LOCKED"


def validate() -> None:
    assert FROZEN_DATE == "2026-07-30"
    assert ENGINE == "arch" and ENGINE_VERSION == "8.0.0"
    assert MODELS == ("gjr_garch", "egarch")
    assert DISTRIBUTIONS == ("normal", "student_t", "ged")
    assert START_COUNT == 3
    assert OPTIMIZER == "SLSQP"
    assert KKT_DIRECTIONAL_TOLERANCE > 0.0
    assert MIN_CALIBRATION_ROWS > MIN_VALIDATION_ROWS > 0
    assert EVALUATION_ACCESS == "LOCKED"


validate()
