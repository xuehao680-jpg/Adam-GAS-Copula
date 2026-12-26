"""Frozen Phase 0/1 constants for the independent H19 Copula project.

Passing this validation does not authorize a development or evaluation run.
Evaluation access remains locked until a later release manifest exists.
"""

from __future__ import annotations

PROTOCOL_ID = "h19_gas_adam_copula_application_v1_phase1"
PHASE = "PHASE_1_MATH_CORE"
EVIDENCE_LEVEL = "FORMULA_TESTED"
EVALUATION_ACCESS = "LOCKED"
PRIMARY_MARGIN = "exact_a1"
ROBUSTNESS_MARGIN = "legacy_h5_a1"
CANONICAL_MARGIN_PARAMETER_ORDER = ("omega", "beta", "gamma", "delta")
RETROSPECTIVE_EVALUATION_YEARS = tuple(range(2018, 2026))
ANCHOR_MARKET = "S&P_500"
PAIR_MARKETS = (
    "CAC_40",
    "DAX_30",
    "DJIA",
    "FTSE_100",
    "Hang_Seng",
    "IBOVESPA",
    "NASDAQ_Composite",
    "Nikkei_225",
    "S&P_TSX_Composite",
    "SSE_Composite",
    "South_Africa_Top_40",
)
FAMILIES = ("gaussian", "student_t", "clayton")
MODELS = ("static", "gas", "gas_adam")

PIT_EPSILON = 1e-10
RHO_LIMIT = 0.995
CLAYTON_THETA_MIN = 1e-4
SCORE_CLIP = 10.0
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPSILON = 1e-8
STATE_MIN = -20.0
STATE_MAX = 20.0
STATIC_STARTS = (-0.75, 0.0, 0.75)
DYNAMIC_STARTS = (
    (-0.05, 0.80, 0.05),
    (0.00, 0.90, 0.10),
    (0.05, 0.60, 0.20),
)
STATIC_BOUNDS = ((-10.0, 10.0),)
DYNAMIC_BOUNDS = ((-10.0, 10.0), (-0.995, 0.995), (1e-8, 5.0))
STUDENT_T_DF_GRID = (4.0, 6.0, 8.0, 12.0, 20.0, 30.0)
ALIGNMENT_MODES = ("common_date", "same_return_interval", "asia_us_lagged")
OPTIMIZER_OPTIONS = {"maxiter": 2000, "maxfun": 20000, "ftol": 1e-12, "gtol": 1e-8}
KKT_TOLERANCE = 1e-3
REPLAY_TOLERANCE = 1e-9
OBJECTIVE_SENTINEL = 1e100
STATE_PATH_MARGIN = 1e-3

MARGIN_SCORE_CLIP = 10.0
MARGIN_LEVERAGE_CLIP = 10.0
MARGIN_ADAM_BETA1 = 0.9
MARGIN_ADAM_BETA2 = 0.999
MARGIN_EPSILON = 1e-8
MARGIN_STATE_MIN = -30.0
MARGIN_STATE_MAX = 30.0


def validate() -> None:
    assert EVALUATION_ACCESS == "LOCKED"
    assert PRIMARY_MARGIN == "exact_a1"
    assert ROBUSTNESS_MARGIN == "legacy_h5_a1"
    assert CANONICAL_MARGIN_PARAMETER_ORDER == ("omega", "beta", "gamma", "delta")
    assert RETROSPECTIVE_EVALUATION_YEARS == tuple(range(2018, 2026))
    assert ANCHOR_MARKET not in PAIR_MARKETS
    assert len(PAIR_MARKETS) == 11 and len(set(PAIR_MARKETS)) == 11
    assert FAMILIES == ("gaussian", "student_t", "clayton")
    assert 0.0 < PIT_EPSILON < 0.5
    assert 0.0 < RHO_LIMIT < 1.0
    assert 0.0 < CLAYTON_THETA_MIN
    assert 0.0 < ADAM_BETA1 < 1.0 and 0.0 < ADAM_BETA2 < 1.0
    assert STATE_MIN < 0.0 < STATE_MAX
    assert len(STATIC_STARTS) == len(DYNAMIC_STARTS) == 3
    assert len(STATIC_BOUNDS) == 1 and len(DYNAMIC_BOUNDS) == 3
    assert STUDENT_T_DF_GRID == (4.0, 6.0, 8.0, 12.0, 20.0, 30.0)
    assert len(ALIGNMENT_MODES) == 3
    assert KKT_TOLERANCE > 0.0 and REPLAY_TOLERANCE > 0.0
    assert MARGIN_SCORE_CLIP == MARGIN_LEVERAGE_CLIP == 10.0
    assert MARGIN_ADAM_BETA1 == 0.9 and MARGIN_ADAM_BETA2 == 0.999
    assert MARGIN_STATE_MIN < 0.0 < MARGIN_STATE_MAX


validate()
