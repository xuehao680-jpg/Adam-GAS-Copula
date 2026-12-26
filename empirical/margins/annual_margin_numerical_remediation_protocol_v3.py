"""Frozen combined numerical-remediation contract for the D13 annual margins."""

from __future__ import annotations

from . import annual_margin_extension_protocol_v2 as base
from . import d13_exact_uniform_nonsmooth_audit_protocol as exact_audit
from . import d13_robust_uniform_polish_audit_protocol as robust_audit


PROTOCOL_ID = "h19_annual_margin_numerical_remediation_2019_2025_v3"
FROZEN_DATE = "2026-08-01"
BASE_PROTOCOL_ID = base.PROTOCOL_ID
MARKETS = base.MARKETS
YEARS = base.YEARS
IDENTITIES = base.IDENTITIES
EXPECTED_CELLS = base.EXPECTED_CELLS
EXPECTED_ENDPOINTS = base.EXPECTED_ENDPOINTS
EXPECTED_EXACT_ZERO_CELLS = 7
EXPECTED_EXACT_MEAN_CELLS = exact_audit.EXPECTED_CELLS
EXPECTED_ROBUST_CELLS = robust_audit.EXPECTED_CELLS
EXPECTED_EXACT_ZERO_ENDPOINTS = 84
EXPECTED_EXACT_MEAN_ENDPOINTS = exact_audit.EXPECTED_ENDPOINTS
EXPECTED_ROBUST_ENDPOINTS = robust_audit.EXPECTED_ENDPOINTS

ROBUST_RULE = {
    "Scope": "all_35_egarch_cells_and_all_105_regenerated_endpoints",
    "Initial_Fit": "unchanged_three_frozen_starts_and_SLSQP",
    "Polish_Method": robust_audit.POLISH_METHOD,
    "Polish_Options": robust_audit.POLISH_OPTIONS,
    "KKT_Directional_Tolerance": robust_audit.KKT_DIRECTIONAL_TOLERANCE,
    "Replay_Relative_Tolerance": robust_audit.REPLAY_RELATIVE_TOLERANCE,
    "Active_Constraint_Tolerance": robust_audit.ACTIVE_CONSTRAINT_TOLERANCE,
    "Minimum_Forecast_Variance": robust_audit.MIN_FORECAST_VARIANCE,
    "Validation_Used_By_Optimizer_Or_Polish": False,
    "Endpoint_Count_After_Polish": 3,
}
EXACT_MEAN_RULE = {
    "Scope": "all_35_exact_a1_constant_ar1_cells_and_all_420_regenerated_endpoints",
    "Original_Endpoint_Gate_Retained": True,
    "Original_KKT_Tolerance": exact_audit.ORIGINAL_KKT_TOLERANCE,
    "Eligible_Original_Failure": exact_audit.ELIGIBLE_ORIGINAL_FAILURE,
    "Hinge_Distance_Tolerance": exact_audit.HINGE_DISTANCE_TOLERANCE,
    "Hinge_Projection_NLL_Tolerance": exact_audit.HINGE_PROJECTION_NLL_TOLERANCE,
    "Parameter_Interior_Tolerance": exact_audit.PARAMETER_INTERIOR_TOLERANCE,
    "Side_Offsets": exact_audit.SIDE_OFFSETS,
    "Derivative_Step_Fraction": exact_audit.DERIVATIVE_STEP_FRACTION,
    "Clarke_Linf_Tolerance": exact_audit.CLARKE_LINF_TOLERANCE,
    "Positive_Side_Slope_Required": True,
    "Original_Smooth_KKT_Retained_As_Adverse_Field": True,
    "Validation_Used_By_Rule": False,
    "Endpoint_Count_After_Rule": 12,
}
EXACT_ZERO_RULE = {
    "Scope": "NASDAQ_Composite_all_7_later_folds_and_84_endpoints",
    "Rule": "unchanged_exact_a1_zero_fit_and_original_smooth_gate",
    "Nonsmooth_Hinge_Eligibility": False,
    "Endpoint_Count_Per_Cell": 12,
}

FULL_RERUN_REQUIRED = True
RUN1_ENDPOINT_REUSE = "PROHIBITED"
RUN1_OVERWRITE = "PROHIBITED"
NEW_RESULT_NAMESPACE_REQUIRED = True
IDENTITY_CHANGE = "PROHIBITED"
MARKET_DELETION = "PROHIBITED"
THRESHOLD_CHANGE = "PROHIBITED"
ENDPOINT_BUDGET_CHANGE = "PROHIBITED"
VALIDATION_USED_BY_OPTIMIZER = False
VALIDATION_USED_FOR_RESELECTION = False
FAILURE_FALLBACK = "PROHIBITED"
ALL_77_NUMERICALLY_VALID_REQUIRED_FOR_D15 = True
DIAGNOSTIC_POLICY = base.SCALAR_DIAGNOSTIC_POLICY
PANEL_MULTIPLICITY_METHOD = base.DIAGNOSTIC_MULTIPLICITY_METHOD
EXPECTED_UNIFORMITY_TESTS = base.EXPECTED_UNIFORMITY_TESTS
EXPECTED_SERIAL_TESTS = base.EXPECTED_SERIAL_TESTS
EVALUATION_ACCESS = "LOCKED"
PART_E_ACCESS = "LOCKED_PENDING_REMEDIATED_77_CELL_VALIDATION_AND_D15"

UPSTREAM_SHA256 = {
    "base_protocol_manifest.json": "1878d1868a3bbe003b3f8751ef1c3951a563f9c30dc012ae4f3b7c36e4b96b54",
    "base_protocol_validation.json": "ba8abc9e80966616e40ab28055f9212ad4b1fd98dbd55a76d547099faa17f29d",
    "run1_manifest.json": robust_audit.RUN1_MANIFEST_SHA256,
    "run1_validation.json": robust_audit.RUN1_VALIDATION_SHA256,
    "run1_archive_hashes.json": robust_audit.RUN1_ARCHIVE_HASHES_SHA256,
    "robust_single_audit_manifest.json": "adcf5ad49ed133a2754b0ac245e0cd13ef7f281db7cb0baa10d2d0e78f9b99e2",
    "robust_single_audit_validation.json": "1be1586ac0dd8ecfa62f839d85242d70e182ae904f46021742d4536a70238f65",
    "robust_full_audit_manifest.json": "363244037ad0d1e771e5b311cc7ed5b7b260d51e4579499f9c655f44cc45dc05",
    "robust_full_audit_validation.json": "07eaeb9e804783f12ea63476b988ceb78fe866f7b587fb1a5b5a467a6c8c21e8",
    "robust_full_audit_hashes.json": "13341c74346e59f05e37125f4a78942e11f3d83938e20873767e56595bb24ade",
    "exact_single_audit_manifest.json": "77217ed1c1b4370a2c02d5b91134ec734318858e2ab0720202a4c9ca014cdb01",
    "exact_single_audit_validation.json": "2c842ebc7555d3f191cc65f3d91abec125ec3c1433d89f4e02072daeec7d60ce",
    "exact_full_audit_v1_manifest.json": exact_audit.PREDECESSOR_MANIFEST_SHA256,
    "exact_full_audit_v2_manifest.json": "9c509ee6a5952d3c1d4512bf45d6f62399f42ddbbf48668507ae762d0fe98752",
    "exact_full_audit_v2_validation.json": "6e261220f79eac513ef2131ba134cab311fd392995d5417b330f3e372a0ebb1e",
    "exact_full_audit_v2_hashes.json": "352c892757e9d6a5a42637dd07dc4bd20271fddcc97c721bff67a5eecb674071",
}

UPSTREAM_RELATIVE_PATHS = {
    "base_protocol_manifest.json": "annual_margin_extension_protocol_v2_run3/manifest.json",
    "base_protocol_validation.json": "annual_margin_extension_protocol_v2_run3/validation.json",
    "run1_manifest.json": "annual_margin_extension_2019_2025_v2_run1/manifest.json",
    "run1_validation.json": "annual_margin_extension_2019_2025_v2_run1/validation.json",
    "run1_archive_hashes.json": "annual_margin_extension_2019_2025_v2_run1/archive_hashes.json",
    "robust_single_audit_manifest.json": "d13_robust_kkt_failure_audit_v1/manifest.json",
    "robust_single_audit_validation.json": "d13_robust_kkt_failure_audit_v1/validation.json",
    "robust_full_audit_manifest.json": "d13_robust_uniform_polish_audit_v1/manifest.json",
    "robust_full_audit_validation.json": "d13_robust_uniform_polish_audit_v1/validation.json",
    "robust_full_audit_hashes.json": "d13_robust_uniform_polish_audit_v1/archive_hashes.json",
    "exact_single_audit_manifest.json": "d13_exact_hinge_failure_audit_v1/manifest.json",
    "exact_single_audit_validation.json": "d13_exact_hinge_failure_audit_v1/validation.json",
    "exact_full_audit_v1_manifest.json": "d13_exact_mean_uniform_nonsmooth_audit_v1/manifest.json",
    "exact_full_audit_v2_manifest.json": "d13_exact_mean_uniform_nonsmooth_audit_v2/manifest.json",
    "exact_full_audit_v2_validation.json": "d13_exact_mean_uniform_nonsmooth_audit_v2/validation.json",
    "exact_full_audit_v2_hashes.json": "d13_exact_mean_uniform_nonsmooth_audit_v2/archive_hashes.json",
}

ENGINE_SOURCE_FILES = tuple(
    dict.fromkeys(
        (
            *base.ENGINE_SOURCE_FILES,
            "annual_margin_extension_protocol_v2.py",
            "d13_robust_uniform_polish_audit_protocol.py",
            "d13_exact_uniform_nonsmooth_audit_protocol.py",
            "annual_margin_numerical_remediation_protocol_v3.py",
        )
    )
)


def validate() -> None:
    assert EXPECTED_CELLS == 77 and EXPECTED_ENDPOINTS == 609
    assert EXPECTED_EXACT_ZERO_CELLS + EXPECTED_EXACT_MEAN_CELLS + EXPECTED_ROBUST_CELLS == 77
    assert (
        EXPECTED_EXACT_ZERO_ENDPOINTS + EXPECTED_EXACT_MEAN_ENDPOINTS + EXPECTED_ROBUST_ENDPOINTS
        == 609
    )
    assert ROBUST_RULE["KKT_Directional_Tolerance"] == 0.01
    assert EXACT_MEAN_RULE["Original_KKT_Tolerance"] == 1e-3
    assert EXACT_MEAN_RULE["Clarke_Linf_Tolerance"] == 1e-3
    assert EXACT_ZERO_RULE["Nonsmooth_Hinge_Eligibility"] is False
    assert FULL_RERUN_REQUIRED and NEW_RESULT_NAMESPACE_REQUIRED
    assert RUN1_ENDPOINT_REUSE == RUN1_OVERWRITE == "PROHIBITED"
    assert IDENTITY_CHANGE == MARKET_DELETION == THRESHOLD_CHANGE == "PROHIBITED"
    assert ENDPOINT_BUDGET_CHANGE == FAILURE_FALLBACK == "PROHIBITED"
    assert VALIDATION_USED_BY_OPTIMIZER is False
    assert VALIDATION_USED_FOR_RESELECTION is False
    assert ALL_77_NUMERICALLY_VALID_REQUIRED_FOR_D15 is True
    assert EXPECTED_UNIFORMITY_TESTS == 154 and EXPECTED_SERIAL_TESTS == 308
    assert EVALUATION_ACCESS == "LOCKED" and PART_E_ACCESS.startswith("LOCKED")
    assert UPSTREAM_SHA256.keys() == UPSTREAM_RELATIVE_PATHS.keys()
    assert all(len(value) == 64 for value in UPSTREAM_SHA256.values())


validate()
