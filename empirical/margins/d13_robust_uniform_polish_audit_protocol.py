"""Frozen development-only contract for the full D13 EGARCH polish audit."""

from __future__ import annotations

from . import annual_margin_extension_protocol_v2 as annual_protocol
from . import robust_margin_protocol


PROTOCOL_ID = "h19_d13_robust_uniform_polish_audit_v1"
EVIDENCE_STATUS = "DEVELOPMENT_NUMERICAL_AUDIT"
RUN1_MANIFEST_SHA256 = "535b69352d529b894000e3807dc94c12b72a41b82701a8f82df0b99b3cd78136"
RUN1_VALIDATION_SHA256 = "a1ef6b6b7a357ca96b59d0fb4e89c5724adeb0797aa73fc40a39cb1925f027d8"
RUN1_ARCHIVE_HASHES_SHA256 = "8920d60cd6d2f51243d5adfac461ac96980bff896dbe54f9b8e93562ad545d22"
ROBUST_MARKETS = tuple(
    market
    for market in annual_protocol.MARKETS
    if annual_protocol.IDENTITIES[market]["Adapter"] == "robust"
)
YEARS = annual_protocol.YEARS
EXPECTED_CELLS = annual_protocol.EXPECTED_ROBUST_CELLS
EXPECTED_ENDPOINTS_PER_CELL = annual_protocol.ROBUST_ENDPOINTS_PER_CELL
EXPECTED_ENDPOINTS = annual_protocol.EXPECTED_ROBUST_ENDPOINTS
POLISH_METHOD = "SLSQP"
POLISH_OPTIONS = {"maxiter": 10000, "ftol": 1e-13, "disp": False}
KKT_DIRECTIONAL_TOLERANCE = robust_margin_protocol.KKT_DIRECTIONAL_TOLERANCE
REPLAY_RELATIVE_TOLERANCE = robust_margin_protocol.REPLAY_RELATIVE_TOLERANCE
ACTIVE_CONSTRAINT_TOLERANCE = robust_margin_protocol.ACTIVE_CONSTRAINT_TOLERANCE
MIN_FORECAST_VARIANCE = robust_margin_protocol.MIN_FORECAST_VARIANCE
FIT_SAMPLE = "calibration_only"
VALIDATION_USED_BY_OPTIMIZER = False
MARKET_SPECIFIC_EXCEPTION = "PROHIBITED"
THRESHOLD_CHANGE = "PROHIBITED"
FAILURE_FALLBACK = "PROHIBITED"
FORMAL_EVALUATION_ACCESS = "PROHIBITED"
REMEDIATION_AUTHORIZATION = "NONE_AUDIT_ONLY"


def validate() -> None:
    assert len(ROBUST_MARKETS) == 5
    assert len(YEARS) == 7
    assert EXPECTED_CELLS == len(ROBUST_MARKETS) * len(YEARS) == 35
    assert EXPECTED_ENDPOINTS_PER_CELL == 3
    assert EXPECTED_ENDPOINTS == EXPECTED_CELLS * EXPECTED_ENDPOINTS_PER_CELL
    assert POLISH_METHOD == annual_protocol.ROBUST_SOLVER == "SLSQP"
    assert KKT_DIRECTIONAL_TOLERANCE == 0.01
    assert VALIDATION_USED_BY_OPTIMIZER is False
    assert MARKET_SPECIFIC_EXCEPTION == "PROHIBITED"
    assert THRESHOLD_CHANGE == "PROHIBITED"
    assert FAILURE_FALLBACK == "PROHIBITED"
    assert FORMAL_EVALUATION_ACCESS == "PROHIBITED"
    assert all(
        len(value) == 64
        for value in (
            RUN1_MANIFEST_SHA256,
            RUN1_VALIDATION_SHA256,
            RUN1_ARCHIVE_HASHES_SHA256,
        )
    )


validate()
