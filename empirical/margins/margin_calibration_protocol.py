"""Frozen H19 Phase 3 margin-calibration development protocol."""

from __future__ import annotations


PROTOCOL_ID = "h19_margin_calibration_development_v1"
FROZEN_DATE = "2026-07-30"
UPSTREAM_PANEL_PROTOCOL_ID = "h19_exact_a1_margin_development_v2"
UPSTREAM_PANEL_MANIFEST_SHA256 = "9f303fda397ac341da924f59a10d449caa4f574469893f79d661932906159b59"
MARKET_COUNT = 12
PRIMARY_UNIFORMITY_TESTS = ("kolmogorov_smirnov", "cramer_von_mises")
SERIAL_TESTS = (
    "pit_ljung_box_10",
    "pit_ljung_box_20",
    "squared_residual_ljung_box_10",
    "squared_residual_ljung_box_20",
)
MULTIPLICITY_METHOD = "holm"
FAMILYWISE_ALPHA = 0.05
STANDARDIZED_DEVIATION_LIMIT = 3.2905267314919255
PIT_VARIANCE_TARGET = 1.0 / 12.0
PIT_VARIANCE_ABSOLUTE_TOLERANCE = 0.02
MAX_PIT_CLIP_FRACTION = 0.001
TAIL_PROBABILITIES = (0.01, 0.05, 0.95, 0.99)
SELECTION_METRIC = "validation_mean_negative_log_likelihood"
SELECTION_RULE = "lowest_nll_among_candidates_passing_all_calibration_gates"
MEAN_CANDIDATES = ("zero", "constant", "ar1")
INNOVATION_CANDIDATES = ("normal", "student_t", "ged", "skewed_student_t")
ROBUSTNESS_MARGINS = ("gjr_garch", "egarch", "legacy_h5_a1")
SKEWED_T_ACTIVATION = "material_asymmetry_in_frozen_2018_audit"
EVALUATION_ACCESS = "LOCKED"


def validate() -> None:
    assert FROZEN_DATE == "2026-07-30"
    assert MARKET_COUNT == 12
    assert MULTIPLICITY_METHOD == "holm"
    assert 0.0 < FAMILYWISE_ALPHA < 1.0
    assert PRIMARY_UNIFORMITY_TESTS == (
        "kolmogorov_smirnov",
        "cramer_von_mises",
    )
    assert SELECTION_RULE.startswith("lowest_nll_among_candidates_passing")
    assert EVALUATION_ACCESS == "LOCKED"
    assert 0.0 <= MAX_PIT_CLIP_FRACTION < 0.01


validate()
