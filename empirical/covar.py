"""Point-conditional local CoVaR; no fitting, QMC, or portfolio data."""

import math
from .common import check_stop


def conditional_inverse(family, dependence, u, p):
    check_stop()
    import numpy as np
    from scipy.stats import norm, t

    d = np.asarray(dependence, dtype=float)
    if not np.isfinite(d).all() or not (0 < u < 1 and 0 < p < 1):
        raise ValueError("Invalid point-conditional probability input")
    if family == "clayton":
        if (d <= 0).any():
            raise ValueError("Nonpositive Clayton parameter")
        loga = np.logaddexp(np.log(np.expm1(-d / (1 + d) * np.log(p))), d * np.log(u))
        result = np.exp(np.log(u) - loga / d)
    else:
        if (np.abs(d) >= 1).any():
            raise ValueError("Invalid conditional correlation")
        if family == "gaussian":
            result = norm.cdf(d * norm.ppf(u) + np.sqrt(1 - d * d) * norm.ppf(p))
        elif family.startswith("student_t_df_"):
            nu = float(family.rsplit("_", 1)[1])
            x = t.ppf(u, nu)
            result = t.cdf(
                d * x + np.sqrt((nu + x * x) * (1 - d * d) / (nu + 1)) * t.ppf(p, nu + 1), nu
            )
        else:
            raise ValueError("Unknown fixed family: " + family)
    if not np.isfinite(result).all() or ((result <= 0) | (result >= 1)).any():
        raise FloatingPointError("Conditional inverse reached probability boundary")
    check_stop()
    return result


def conditional_cdf(family, dependence, u, v):
    check_stop()
    import numpy as np
    from scipy.stats import norm, t

    d = np.asarray(dependence, dtype=float)
    if family == "clayton":
        logsum = np.logaddexp(-d * np.log(u), -d * np.log(v))
        loga = logsum + np.log1p(-np.exp(-logsum))
        result = np.exp(-(d + 1) * np.log(u) - (1 + 1 / d) * loga)
    elif family == "gaussian":
        result = norm.cdf((norm.ppf(v) - d * norm.ppf(u)) / np.sqrt(1 - d * d))
    elif family.startswith("student_t_df_"):
        nu = float(family.rsplit("_", 1)[1])
        x = t.ppf(u, nu)
        result = t.cdf(
            (t.ppf(v, nu) - d * x) / np.sqrt((nu + x * x) * (1 - d * d) / (nu + 1)), nu + 1
        )
    else:
        raise ValueError("Unknown fixed family: " + family)
    check_stop()
    return result


def margin_quantile(probability, identity):
    check_stop()
    import numpy as np
    from scipy.stats import norm, t, gennorm
    from scipy.special import gammaln

    dist, shape = identity["distribution"], float(identity["shape"])
    if dist == "normal":
        result = norm.ppf(probability)
    elif dist in ("t", "student_t") and shape > 2:
        result = t.ppf(probability, shape) * np.sqrt((shape - 2) / shape)
    elif dist == "ged" and shape > 0:
        result = gennorm.ppf(probability, shape) * np.exp(
            0.5 * (gammaln(1 / shape) - gammaln(3 / shape))
        )
    else:
        raise ValueError("Invalid fixed marginal distribution")
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite marginal quantile")
    check_stop()
    return result


def covar_for_path(case, path, metadata):
    """Return daily test scenarios and equal-date means for an accepted path.

    The input path requires dependence_before_return and local partner mu_b,
    h_b; standard GAS may supply a read-only replay from accepted old fits.
    """
    check_stop()
    import numpy as np
    import pandas as pd

    test = path.loc[path.role.eq("test")].reset_index(drop=True)
    if test.empty:
        raise ValueError("No complete annual test dates")
    family = case["family_key"]
    if family == "student_t":
        family = f"student_t_df_{int(case['df'])}"
    dep = test.dependence_before_return.to_numpy(float)
    sd, mu = np.sqrt(test.h_b.to_numpy(float)), test.mu_b.to_numpy(float)
    rows, summaries = [], []
    for alpha in (0.01, 0.05):
        check_stop()
        vd = conditional_inverse(family, dep, alpha, alpha)
        vb = conditional_inverse(family, dep, 0.5, alpha)
        error = max(
            float(np.max(np.abs(conditional_cdf(family, dep, alpha, vd) - alpha))),
            float(np.max(np.abs(conditional_cdf(family, dep, 0.5, vb) - alpha))),
        )
        if error > 2e-8:
            raise FloatingPointError("Point-conditional inverse verification failed")
        qd = mu + sd * margin_quantile(vd, metadata["margin_identities"]["b"])
        qb = mu + sd * margin_quantile(vb, metadata["margin_identities"]["b"])
        delta = qd - qb
        row = pd.DataFrame(
            dict(
                date=test.date,
                alpha=alpha,
                covar_distress=qd,
                covar_baseline=qb,
                delta_covar=delta,
                conditional_sd_partner=sd,
                conditional_mean_partner=mu,
                standardized_delta=delta / sd,
                dependence_before_return=dep,
                conditional_probability_distress=vd,
                conditional_probability_baseline=vb,
            )
        )
        if not np.isfinite(row.drop(columns="date").to_numpy(float)).all():
            raise FloatingPointError("Nonfinite local CoVaR scenario")
        rows.append(row)
        summaries.append(
            dict(
                alpha=alpha,
                observations=len(test),
                mean_distress=float(qd.mean()),
                mean_baseline=float(qb.mean()),
                mean_delta=float(delta.mean()),
                mean_standardized_delta=float((delta / sd).mean()),
                maximum_conditional_inverse_error=error,
            )
        )
    check_stop()
    return pd.concat(rows, ignore_index=True), summaries
