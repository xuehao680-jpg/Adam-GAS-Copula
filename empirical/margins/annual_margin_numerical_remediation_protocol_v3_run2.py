"""Release-corrected pre-outcome D13 v3 remediation protocol."""

from __future__ import annotations

from . import annual_margin_numerical_remediation_protocol_v3 as design


PROTOCOL_ID = "h19_annual_margin_numerical_remediation_2019_2025_v3_run2"
FROZEN_DATE = design.FROZEN_DATE
BASE_PROTOCOL_ID = design.BASE_PROTOCOL_ID
MARKETS = design.MARKETS
YEARS = design.YEARS
IDENTITIES = design.IDENTITIES
EXPECTED_CELLS = design.EXPECTED_CELLS
EXPECTED_ENDPOINTS = design.EXPECTED_ENDPOINTS
EXPECTED_EXACT_ZERO_CELLS = design.EXPECTED_EXACT_ZERO_CELLS
EXPECTED_EXACT_MEAN_CELLS = design.EXPECTED_EXACT_MEAN_CELLS
EXPECTED_ROBUST_CELLS = design.EXPECTED_ROBUST_CELLS
EXPECTED_EXACT_ZERO_ENDPOINTS = design.EXPECTED_EXACT_ZERO_ENDPOINTS
EXPECTED_EXACT_MEAN_ENDPOINTS = design.EXPECTED_EXACT_MEAN_ENDPOINTS
EXPECTED_ROBUST_ENDPOINTS = design.EXPECTED_ROBUST_ENDPOINTS
ROBUST_RULE = design.ROBUST_RULE
EXACT_MEAN_RULE = design.EXACT_MEAN_RULE
EXACT_ZERO_RULE = design.EXACT_ZERO_RULE
FULL_RERUN_REQUIRED = design.FULL_RERUN_REQUIRED
RUN1_ENDPOINT_REUSE = design.RUN1_ENDPOINT_REUSE
RUN1_OVERWRITE = design.RUN1_OVERWRITE
NEW_RESULT_NAMESPACE_REQUIRED = design.NEW_RESULT_NAMESPACE_REQUIRED
IDENTITY_CHANGE = design.IDENTITY_CHANGE
MARKET_DELETION = design.MARKET_DELETION
THRESHOLD_CHANGE = design.THRESHOLD_CHANGE
ENDPOINT_BUDGET_CHANGE = design.ENDPOINT_BUDGET_CHANGE
VALIDATION_USED_BY_OPTIMIZER = design.VALIDATION_USED_BY_OPTIMIZER
VALIDATION_USED_FOR_RESELECTION = design.VALIDATION_USED_FOR_RESELECTION
FAILURE_FALLBACK = design.FAILURE_FALLBACK
ALL_77_NUMERICALLY_VALID_REQUIRED_FOR_D15 = design.ALL_77_NUMERICALLY_VALID_REQUIRED_FOR_D15
DIAGNOSTIC_POLICY = design.DIAGNOSTIC_POLICY
PANEL_MULTIPLICITY_METHOD = design.PANEL_MULTIPLICITY_METHOD
EXPECTED_UNIFORMITY_TESTS = design.EXPECTED_UNIFORMITY_TESTS
EXPECTED_SERIAL_TESTS = design.EXPECTED_SERIAL_TESTS
EVALUATION_ACCESS = design.EVALUATION_ACCESS
PART_E_ACCESS = design.PART_E_ACCESS

PREDECESSOR_SHA256 = {
    "manifest.json": "9bd66b58596ea90979f4674f7b2931b76e2c710b16bebb6227d3768cb49f193e",
    "validation.json": "cb4912422924faf5e2386c1524b2632fe05c0b706f3b96c1b5f7262d42c0b7a6",
    "archive_hashes.json": "d39764e26db35c88ccdeb538155018316e9eca6f5325407ad9e4f466a393a9f5",
}
RELEASE_BINDING_SHA256 = {
    "manifest.json": "832c59279d8dc572ca45b860d71f041b1cc0e964a064512b06b7b836314b2124",
    "validation.json": "5303e3d8fbbf6c523506c6237336ba92a679513546e25d9a14f64c8888076e61",
}
AUTHORITATIVE_UPSTREAM_SHA256 = {
    "base_protocol_manifest.json": design.UPSTREAM_SHA256["base_protocol_manifest.json"],
    "base_protocol_validation.json": design.UPSTREAM_SHA256["base_protocol_validation.json"],
    "run1_manifest.json": design.UPSTREAM_SHA256["run1_manifest.json"],
    "run1_validation.json": design.UPSTREAM_SHA256["run1_validation.json"],
    "run1_archive_hashes.json": design.UPSTREAM_SHA256["run1_archive_hashes.json"],
    "robust_full_audit_manifest.json": design.UPSTREAM_SHA256["robust_full_audit_manifest.json"],
    "robust_full_audit_validation.json": design.UPSTREAM_SHA256[
        "robust_full_audit_validation.json"
    ],
    "robust_full_audit_hashes.json": design.UPSTREAM_SHA256["robust_full_audit_hashes.json"],
    "exact_full_audit_v1_manifest.json": design.UPSTREAM_SHA256[
        "exact_full_audit_v1_manifest.json"
    ],
    "exact_full_audit_v2_manifest.json": design.UPSTREAM_SHA256[
        "exact_full_audit_v2_manifest.json"
    ],
    "exact_full_audit_v2_validation.json": design.UPSTREAM_SHA256[
        "exact_full_audit_v2_validation.json"
    ],
    "exact_full_audit_v2_hashes.json": design.UPSTREAM_SHA256["exact_full_audit_v2_hashes.json"],
}
AUTHORITATIVE_UPSTREAM_PATHS = {
    key: design.UPSTREAM_RELATIVE_PATHS[key] for key in AUTHORITATIVE_UPSTREAM_SHA256
}
SUPERSEDED_DIAGNOSTIC_SHA256 = {
    key: value for key, value in design.UPSTREAM_SHA256.items() if "single_audit" in key
}
ENGINE_SOURCE_FILES = tuple(
    dict.fromkeys(
        (
            *design.ENGINE_SOURCE_FILES,
            "annual_margin_numerical_remediation_protocol_v3_run2.py",
            "numerical_remediation_fits_v3.py",
            "freeze_d13_single_failure_release_binding_v2.py",
            "validate_d13_single_failure_release_binding_v2.py",
        )
    )
)


def validate() -> None:
    assert EXPECTED_CELLS == 77 and EXPECTED_ENDPOINTS == 609
    assert AUTHORITATIVE_UPSTREAM_SHA256.keys() == AUTHORITATIVE_UPSTREAM_PATHS.keys()
    assert len(SUPERSEDED_DIAGNOSTIC_SHA256) == 4
    assert all(
        len(value) == 64
        for value in (
            *PREDECESSOR_SHA256.values(),
            *RELEASE_BINDING_SHA256.values(),
            *AUTHORITATIVE_UPSTREAM_SHA256.values(),
            *SUPERSEDED_DIAGNOSTIC_SHA256.values(),
        )
    )
    assert MARKET_DELETION == THRESHOLD_CHANGE == "PROHIBITED"
    assert EVALUATION_ACCESS == "LOCKED"


validate()
