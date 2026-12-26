import math
import numpy as np
import pandas as pd
from scipy.stats import t, gennorm
from scipy.special import gamma
from .margins import margins as mar, margin_means as means


def forecast(y, spec, vector, mp):
    y = np.asarray(y, float)
    if spec["Model"] == "exact_a1":
        mu = means.conditional_mean_path(y, means.MeanParameters(**mp))
        f = mar.filter_margin(
            y,
            mar.MarginParameters.from_canonical(vector),
            "exact_a1",
            distribution=spec["Distribution"],
            shape=spec["Shape"],
            conditional_mean=mu,
        )
        return pd.DataFrame(
            dict(
                conditional_mean=mu,
                forecast_variance=f.forecast_variance,
                standardized_residual=f.standardized_residual,
                pit=f.pit,
                log_density=f.log_density,
            )
        )
    assert spec["Model"] == "egarch" and len(vector) == 5
    omega, alpha, gamma_, beta, shape = map(float, vector)
    weights = 0.94 ** np.arange(min(75, len(y)))
    weights /= weights.sum()
    backcast = math.log(float(weights @ (y[: len(weights)] ** 2)))
    h = np.empty(len(y))
    z = np.empty(len(y))
    lnh = omega + beta * backcast
    for i in range(len(y)):
        if i:
            lnh = (
                omega
                + alpha * (abs(z[i - 1]) - math.sqrt(2 / math.pi))
                + gamma_ * z[i - 1]
                + beta * lnh
            )
        if not math.isfinite(lnh) or abs(lnh) > 700:
            raise ValueError("EGARCH unbounded recurrence outside finite range")
        h[i] = math.exp(lnh)
        z[i] = y[i] / math.sqrt(h[i])
    law = (
        t(df=shape, scale=math.sqrt((shape - 2) / shape))
        if spec["Distribution"] == "student_t"
        else gennorm(beta=shape, scale=math.sqrt(gamma(1 / shape) / gamma(3 / shape)))
    )
    return pd.DataFrame(
        dict(
            conditional_mean=np.zeros(len(y)),
            forecast_variance=h,
            standardized_residual=z,
            pit=np.clip(law.cdf(z), 1e-10, 1 - 1e-10),
            log_density=law.logpdf(z) - 0.5 * np.log(h),
        )
    )
