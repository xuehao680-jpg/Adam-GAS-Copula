"""Frozen development protocol for H19 exact-A1 marginal fitting."""

from __future__ import annotations


PROTOCOL_ID = "h19_exact_a1_margin_development_v2"
CONVENTION = "exact_a1"
PARAMETER_ORDER = ("omega", "beta", "gamma", "delta")
PARAMETER_BOUNDS = (
    (-10.0, 10.0),
    (0.0, 0.999),
    (1e-8, 5.0),
    (0.0, 5.0),
)
START_TEMPLATES = (
    (0.80, 0.05, 0.05),
    (0.95, 0.10, 0.10),
    (0.60, 0.20, 0.20),
)
DISTRIBUTION_SHAPES = {
    "normal": (0.0,),
    "t": (4.0, 6.0, 8.0, 12.0, 20.0, 30.0),
    "ged": (1.25, 1.5, 2.0, 2.5),
}
# Every solver starts independently from each prespecified start. SLSQP and
# Nelder-Mead were added uniformly after the v1 TSX cell exposed inadequate
# coverage by Powell/L-BFGS-B; no statistical or acceptance gate changed.
SOLVER_SEQUENCE = ("Powell", "L-BFGS-B", "SLSQP", "Nelder-Mead")
POWELL_OPTIONS = {
    "maxiter": 2000,
    "maxfev": 20000,
    "xtol": 1e-8,
    "ftol": 1e-10,
}
LBFGSB_OPTIONS = {
    "maxiter": 2000,
    "maxfun": 20000,
    "ftol": 1e-12,
    "gtol": 1e-8,
}
SLSQP_OPTIONS = {"maxiter": 2000, "ftol": 1e-12}
NELDER_MEAD_OPTIONS = {
    "maxiter": 5000,
    "maxfev": 20000,
    "xatol": 1e-8,
    "fatol": 1e-10,
}
OBJECTIVE_SENTINEL = 1e100
REPLAY_TOLERANCE = 1e-9
KKT_TOLERANCE = 1e-3
STATE_PATH_MARGIN = 1e-3
MIN_CALIBRATION_ROWS = 1000
MIN_VALIDATION_ROWS = 500


def validate() -> None:
    assert CONVENTION == "exact_a1"
    assert PARAMETER_ORDER == ("omega", "beta", "gamma", "delta")
    assert len(PARAMETER_BOUNDS) == 4
    assert len(START_TEMPLATES) == 3
    assert SOLVER_SEQUENCE == ("Powell", "L-BFGS-B", "SLSQP", "Nelder-Mead")
    assert DISTRIBUTION_SHAPES["normal"] == (0.0,)
    assert MIN_CALIBRATION_ROWS > MIN_VALIDATION_ROWS > 0


validate()
