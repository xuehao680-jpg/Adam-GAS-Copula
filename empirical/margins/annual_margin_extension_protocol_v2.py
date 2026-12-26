"""Frozen 2019-2025 development-margin extension contract for H19."""

from __future__ import annotations


PROTOCOL_ID = "h19_annual_margin_extension_2019_2025_v2"
FROZEN_DATE = "2026-08-01"
SELECTION_LOCK_PROTOCOL_ID = "h19_working_margin_selection_lock_2018_v2"
SELECTION_LOCK_ARCHIVE = "selection_identity_lock_2018_v2_run2"
YEARS = tuple(range(2019, 2026))
MARKETS = (
    "CAC_40",
    "DAX_30",
    "DJIA",
    "FTSE_100",
    "Hang_Seng",
    "IBOVESPA",
    "NASDAQ_Composite",
    "Nikkei_225",
    "S&P_500",
    "SSE_Composite",
    "South_Africa_Top_40",
)
EXPECTED_CELLS = 77
PRIMARY_PAIRS = 10
IDENTITIES = {
    "CAC_40": {
        "Canonical_Candidate_ID": "exact_a1_constant/t_6",
        "Candidate_Group": "exact_a1_constant",
        "Adapter": "exact_a1_mean",
        "Model": "exact_a1",
        "Mean_Specification": "constant",
        "Distribution": "t",
        "Shape": 6.0,
        "Shape_Mode": "fixed_candidate_identity",
        "Parameter_Order": ["mean_intercept", "mean_ar1", "omega", "beta", "gamma", "delta"],
    },
    "DAX_30": {
        "Canonical_Candidate_ID": "exact_a1_constant/t_6",
        "Candidate_Group": "exact_a1_constant",
        "Adapter": "exact_a1_mean",
        "Model": "exact_a1",
        "Mean_Specification": "constant",
        "Distribution": "t",
        "Shape": 6.0,
        "Shape_Mode": "fixed_candidate_identity",
        "Parameter_Order": ["mean_intercept", "mean_ar1", "omega", "beta", "gamma", "delta"],
    },
    "DJIA": {
        "Canonical_Candidate_ID": "exact_a1_ar1/t_4",
        "Candidate_Group": "exact_a1_ar1",
        "Adapter": "exact_a1_mean",
        "Model": "exact_a1",
        "Mean_Specification": "ar1",
        "Distribution": "t",
        "Shape": 4.0,
        "Shape_Mode": "fixed_candidate_identity",
        "Parameter_Order": ["mean_intercept", "mean_ar1", "omega", "beta", "gamma", "delta"],
    },
    "FTSE_100": {
        "Canonical_Candidate_ID": "egarch_zero/student_t",
        "Candidate_Group": "egarch_zero",
        "Adapter": "robust",
        "Model": "egarch",
        "Mean_Specification": "zero",
        "Distribution": "student_t",
        "Shape": None,
        "Shape_Mode": "annual_continuous_parameter_refit",
        "Parameter_Order": ["omega", "alpha[1]", "gamma[1]", "beta[1]", "nu"],
    },
    "Hang_Seng": {
        "Canonical_Candidate_ID": "egarch_zero/student_t",
        "Candidate_Group": "egarch_zero",
        "Adapter": "robust",
        "Model": "egarch",
        "Mean_Specification": "zero",
        "Distribution": "student_t",
        "Shape": None,
        "Shape_Mode": "annual_continuous_parameter_refit",
        "Parameter_Order": ["omega", "alpha[1]", "gamma[1]", "beta[1]", "nu"],
    },
    "IBOVESPA": {
        "Canonical_Candidate_ID": "exact_a1_ar1/t_6",
        "Candidate_Group": "exact_a1_ar1",
        "Adapter": "exact_a1_mean",
        "Model": "exact_a1",
        "Mean_Specification": "ar1",
        "Distribution": "t",
        "Shape": 6.0,
        "Shape_Mode": "fixed_candidate_identity",
        "Parameter_Order": ["mean_intercept", "mean_ar1", "omega", "beta", "gamma", "delta"],
    },
    "NASDAQ_Composite": {
        "Canonical_Candidate_ID": "exact_a1_zero/t_6",
        "Candidate_Group": "exact_a1_zero",
        "Adapter": "exact_a1_zero",
        "Model": "exact_a1",
        "Mean_Specification": "zero",
        "Distribution": "t",
        "Shape": 6.0,
        "Shape_Mode": "fixed_candidate_identity",
        "Parameter_Order": ["omega", "beta", "gamma", "delta"],
    },
    "Nikkei_225": {
        "Canonical_Candidate_ID": "exact_a1_constant/t_4",
        "Candidate_Group": "exact_a1_constant",
        "Adapter": "exact_a1_mean",
        "Model": "exact_a1",
        "Mean_Specification": "constant",
        "Distribution": "t",
        "Shape": 4.0,
        "Shape_Mode": "fixed_candidate_identity",
        "Parameter_Order": ["mean_intercept", "mean_ar1", "omega", "beta", "gamma", "delta"],
    },
    "S&P_500": {
        "Canonical_Candidate_ID": "egarch_zero/student_t",
        "Candidate_Group": "egarch_zero",
        "Adapter": "robust",
        "Model": "egarch",
        "Mean_Specification": "zero",
        "Distribution": "student_t",
        "Shape": None,
        "Shape_Mode": "annual_continuous_parameter_refit",
        "Parameter_Order": ["omega", "alpha[1]", "gamma[1]", "beta[1]", "nu"],
    },
    "SSE_Composite": {
        "Canonical_Candidate_ID": "egarch_zero/ged",
        "Candidate_Group": "egarch_zero",
        "Adapter": "robust",
        "Model": "egarch",
        "Mean_Specification": "zero",
        "Distribution": "ged",
        "Shape": None,
        "Shape_Mode": "annual_continuous_parameter_refit",
        "Parameter_Order": ["omega", "alpha[1]", "gamma[1]", "beta[1]", "nu"],
    },
    "South_Africa_Top_40": {
        "Canonical_Candidate_ID": "egarch_zero/student_t",
        "Candidate_Group": "egarch_zero",
        "Adapter": "robust",
        "Model": "egarch",
        "Mean_Specification": "zero",
        "Distribution": "student_t",
        "Shape": None,
        "Shape_Mode": "annual_continuous_parameter_refit",
        "Parameter_Order": ["omega", "alpha[1]", "gamma[1]", "beta[1]", "nu"],
    },
}
EXACT_START_COUNT = 3
EXACT_SOLVERS = ("Powell", "L-BFGS-B", "SLSQP", "Nelder-Mead")
EXACT_ENDPOINTS_PER_CELL = 12
ROBUST_START_COUNT = 3
ROBUST_SOLVER = "SLSQP"
ROBUST_ENDPOINTS_PER_CELL = 3
EXPECTED_EXACT_CELLS = 42
EXPECTED_ROBUST_CELLS = 35
EXPECTED_EXACT_ENDPOINTS = 504
EXPECTED_ROBUST_ENDPOINTS = 105
EXPECTED_ENDPOINTS = 609
RANDOM_SEED_POLICY = "none_deterministic_starts_and_solvers"
ANNUAL_PARAMETER_REFIT = True
FIT_SAMPLE = "calibration_only"
VALIDATION_USED_BY_OPTIMIZER = False
USE_2018_PARAMETERS_AS_START = False
WARM_START_ACROSS_FOLDS = False
PATH_REPLAY = "continuous_calibration_then_validation"
VALIDATION_STATE_RESET = False
VALIDATION_USED_FOR_RESELECTION = False
IDENTITY_REFREEZE = "PROHIBITED"
FAILURE_FALLBACK = "PROHIBITED"
SCALAR_DIAGNOSTIC_POLICY = "mandatory_report_not_later_fold_reselection_gate"
OMNIBUS_DIAGNOSTIC_POLICY = "mandatory_report_not_later_fold_reselection_gate"
LATER_FOLD_SCALAR_FAILURE_BLOCKS_FINAL_LOCK = False
LATER_FOLD_OMNIBUS_REJECTION_BLOCKS_FINAL_LOCK = False
NUMERICAL_PATH_FAILURE_BLOCKS_FINAL_LOCK = True
DIAGNOSTIC_FAILURE_REQUIRES_ADVERSE_REGISTRY = True
NUMERICAL_VALIDITY_IS_GATE = True
DIAGNOSTIC_MULTIPLICITY_METHOD = "holm"
DIAGNOSTIC_FAMILYWISE_ALPHA = 0.05
EXPECTED_UNIFORMITY_TESTS = 154
EXPECTED_SERIAL_TESTS = 308
DIAGNOSTIC_FAMILIES = {
    "uniformity": "KS_and_CvM_across_all_77_cells",
    "serial": "PIT_and_squared_residual_Ljung_Box_10_20_across_all_77_cells",
}
EVIDENCE_LEVEL = "DEVELOPMENT_ONLY"
EVALUATION_ACCESS = "LOCKED"
PART_E_ACCESS = "LOCKED_PENDING_77_CELL_VALIDATION_AND_FINAL_MARGIN_LOCK"
MAX_DEFAULT_WORKERS = 2

ENGINE_SOURCE_FILES = (
    "margin_fit_protocol.py",
    "margin_mean_protocol.py",
    "robust_margin_protocol.py",
    "margin_optimizer.py",
    "mean_margin_optimizer.py",
    "robust_margins.py",
    "margins.py",
    "margin_means.py",
    "margin_calibration.py",
    "margin_data.py",
    "protocol.py",
    "marginal_pit.py",
    "margin_calibration_protocol.py",
    "pit_diagnostics.py",
    "data_protocol.py",
    "fold_protocol.py",
)

FROZEN_INPUT_SHA256 = {
    "Fold_Manifest": "cb350b2bbb7d0b1ffbfedd13818424f67a73c769156f8cd12da24695db5d9d33",
    "Fold_Validation": "0406c382e72f86a589e0fad029344e74b4a0a3f72dd0384a8a4fa73a384a8b70",
    "Selection_Candidate_Manifest": "3e16e41c1122a84dfa910ee678c43a776330920cf3a3823dd1560767135703a6",
    "Selection_Validation": "30e45485b0f00f2184010f1851e3578e3825432438a2fa2089f4665817804624",
    "Selection_Release": "37ff5f75fe25961015ff657f99dfa030f13e523b4d52be7bb66a334b34958335",
    "Selection_Release_Validation": "11885ee85b6c4e0f5e43a9e5bd6629ab80be900a0371a1784dbd58730a988a2e",
    "Selected_Specifications": "08c9d3f94c120dd3d4405f0432cae15949bc180f18eb12d0e9327dd74aa6bb45",
}


def validate() -> None:
    assert len(MARKETS) == 11 and len(YEARS) == 7
    assert EXPECTED_CELLS == len(MARKETS) * len(YEARS)
    assert set(IDENTITIES) == set(MARKETS)
    assert IDENTITIES["NASDAQ_Composite"]["Canonical_Candidate_ID"] == "exact_a1_zero/t_6"
    assert sum(item["Adapter"] == "exact_a1_mean" for item in IDENTITIES.values()) == 5
    assert sum(item["Adapter"] == "exact_a1_zero" for item in IDENTITIES.values()) == 1
    assert sum(item["Adapter"] == "robust" for item in IDENTITIES.values()) == 5
    assert EXACT_ENDPOINTS_PER_CELL == EXACT_START_COUNT * len(EXACT_SOLVERS)
    assert ROBUST_ENDPOINTS_PER_CELL == ROBUST_START_COUNT
    assert EXPECTED_EXACT_CELLS + EXPECTED_ROBUST_CELLS == EXPECTED_CELLS
    assert EXPECTED_EXACT_ENDPOINTS == EXPECTED_EXACT_CELLS * EXACT_ENDPOINTS_PER_CELL
    assert EXPECTED_ROBUST_ENDPOINTS == EXPECTED_ROBUST_CELLS * ROBUST_ENDPOINTS_PER_CELL
    assert EXPECTED_ENDPOINTS == EXPECTED_EXACT_ENDPOINTS + EXPECTED_ROBUST_ENDPOINTS
    assert VALIDATION_USED_BY_OPTIMIZER is False
    assert USE_2018_PARAMETERS_AS_START is False and WARM_START_ACROSS_FOLDS is False
    assert VALIDATION_STATE_RESET is False
    assert VALIDATION_USED_FOR_RESELECTION is False
    assert FAILURE_FALLBACK == "PROHIBITED"
    assert LATER_FOLD_SCALAR_FAILURE_BLOCKS_FINAL_LOCK is False
    assert LATER_FOLD_OMNIBUS_REJECTION_BLOCKS_FINAL_LOCK is False
    assert NUMERICAL_PATH_FAILURE_BLOCKS_FINAL_LOCK is True
    assert DIAGNOSTIC_FAILURE_REQUIRES_ADVERSE_REGISTRY is True
    assert DIAGNOSTIC_MULTIPLICITY_METHOD == "holm"
    assert DIAGNOSTIC_FAMILYWISE_ALPHA == 0.05
    assert EXPECTED_UNIFORMITY_TESTS == EXPECTED_CELLS * 2
    assert EXPECTED_SERIAL_TESTS == EXPECTED_CELLS * 4
    assert len(ENGINE_SOURCE_FILES) == len(set(ENGINE_SOURCE_FILES)) == 16
    assert EVALUATION_ACCESS == "LOCKED" and PART_E_ACCESS.startswith("LOCKED")
    assert all(len(value) == 64 for value in FROZEN_INPUT_SHA256.values())


validate()
