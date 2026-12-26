"""Pure risk functions copied verbatim from the accepted annual risk evaluation sources; no execution of source scripts."""

from dataclasses import dataclass

import math

import numpy as np

from scipy.special import gammaln, gammaincc

from scipy.stats import norm, t as student_t, gennorm


def require(condition, message):
    if not condition:
        raise AssertionError(message)


@dataclass(frozen=True)
class ExtendedInnovation:
    """Effective innovation parameters, validated without clipping."""

    distribution: str
    shape: float

    def __post_init__(self):
        law = str(self.distribution).strip().lower()
        shape = float(self.shape)
        require(law in ("normal", "t", "ged") and np.isfinite(shape), "Invalid innovation")
        if law == "normal":
            require(shape == 0.0, "Normal shape must be zero")
        elif law == "t":
            require(2.01 <= shape <= 1000.0, "Student-t shape outside extended range")
        else:
            require(0.6 <= shape <= 20.0, "GED shape outside extended range")
        object.__setattr__(self, "distribution", law)
        object.__setattr__(self, "shape", shape)


def extended_ged_lambda(shape):
    return math.exp(0.5 * (float(gammaln(1.0 / shape)) - float(gammaln(3.0 / shape))))


def extended_innovation_quantile_es(innovation, alpha):
    require(0.0 < alpha < 0.5, "Lower-tail alpha must be in (0,.5)")
    law = innovation.distribution
    shape = innovation.shape
    if law == "normal":
        quantile = float(norm.ppf(alpha))
        return quantile, float(-norm.pdf(quantile) / alpha)
    if law == "t":
        x = float(student_t.ppf(alpha, shape))
        scale = math.sqrt((shape - 2.0) / shape)
        log_abs_es = (
            math.log(scale)
            + math.log(shape + x * x)
            - math.log(shape - 1.0)
            + float(student_t.logpdf(x, shape))
            - math.log(alpha)
        )
        return scale * x, -math.exp(log_abs_es)
    lam = extended_ged_lambda(shape)
    quantile = lam * float(gennorm.ppf(alpha, shape))
    a = (abs(quantile) / lam) ** shape
    upper = float(gammaincc(2.0 / shape, a))
    require(upper > 0.0 and math.isfinite(upper), "GED tail moment underflow")
    log_abs_es = (
        math.log(lam)
        + float(gammaln(2.0 / shape))
        - float(gammaln(1.0 / shape))
        + math.log(upper)
        - math.log(2.0 * alpha)
    )
    return quantile, -math.exp(log_abs_es)


def fz0_loss(returns: np.ndarray, quantile: np.ndarray, es: np.ndarray, alpha: float) -> np.ndarray:
    y = np.asarray(returns, dtype=float)
    q = np.asarray(quantile, dtype=float)
    e = np.asarray(es, dtype=float)
    require(0.0 < alpha < 1.0, "Invalid alpha for FZ0")
    require(y.shape == q.shape == e.shape and len(y) > 0, "FZ0 inputs have incompatible shapes")
    require(
        np.isfinite(y).all()
        and np.isfinite(q).all()
        and np.isfinite(e).all()
        and (e < q).all()
        and (q < 0).all(),
        "Invalid FZ0 domain: require finite e < q < 0",
    )
    loss = -((y <= q).astype(float) * (q - y)) / (alpha * e) + q / e + np.log(-e) - 1.0
    require(np.isfinite(loss).all(), "Non-finite FZ0 loss")
    return loss
