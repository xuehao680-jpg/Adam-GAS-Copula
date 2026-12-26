from scipy.optimize import minimize
import numpy as np
from .annual import ADAMS, constants, path_nll, PROFILES
from .common import check_stop


def original_fit(model, c, y, maxiter=1000):
    y = np.ascontiguousarray(y, dtype=float)
    con = constants(c)
    is_adam = model.endswith("gas_adam")
    asym = model == "leverage_gas_adam"
    if model in ("garch", "gjr_garch"):
        bounds = [(1e-08, 10.0), (0.0, 1.0), (0.0, 0.999)] + (
            [(0.0, 1.0)] if model == "gjr_garch" else []
        )
        starts = (
            [[0.01, 0.08, 0.85], [0.03, 0.03, 0.7], [0.003, 0.15, 0.78]]
            if model == "garch"
            else [[0.01, 0.05, 0.85, 0.05], [0.03, 0.03, 0.7, 0.1], [0.003, 0.1, 0.78, 0.02]]
        )
        starts.append(
            [float(np.clip(0.05 * np.mean(y * y), 1e-08, 10.0)), 0.05, 0.9]
            + ([0.0] if model == "gjr_garch" else [])
        )
    elif model == "egarch":
        bounds = [(-10.0, 10.0), (-5.0, 5.0), (-5.0, 5.0), (-0.998, 0.998)]
        starts = [
            [0.0, 0.08, -0.05, 0.9],
            [-0.1, 0.03, -0.12, 0.7],
            [0.1, 0.15, 0.03, 0.8],
            [0.05 * float(np.log(max(np.mean(y * y), 1e-08))), 0.08, -0.04, 0.95],
        ]
    else:
        bounds = [(-10.0, 10.0), (1e-08 if is_adam else 0.0, 5.0), (0.0, 0.999)] + (
            [(0.0, 5.0)] if asym else []
        )
        starts = [
            [0.0, 0.1, 0.8],
            [-0.1, 0.04, 0.7],
            [0.1, 0.18, 0.82],
            [0.05 * float(np.log(max(np.mean(y * y), 1e-08))), 0.07, 0.95],
        ]
        if asym:
            starts = [x + [0.05] for x in starts]

    def loss(p):
        if model in ("garch", "gjr_garch"):
            persistence = p[1] + p[2] + (0.5 * p[3] if model == "gjr_garch" else 0.0)
            if persistence >= 0.999:
                return 10000000000.0 + persistence * 1000000.0
        value = path_nll(model, c, p, y, con)[1]
        return float(value) if np.isfinite(value) else 1000000000000.0

    initial_values = [loss(np.array(s, dtype=float)) for s in starts]
    winners = []
    nfev = nit = successes = failures = 0
    for s in starts:
        r = minimize(
            loss,
            np.array(s, dtype=float),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": maxiter, "maxls": 100, "ftol": 1e-10},
        )
        nfev += int(r.nfev)
        nit += int(r.nit)
        if r.success and np.isfinite(r.fun) and (r.fun < 10000000000.0):
            successes += 1
            winners.append((float(r.fun), r.x, "converged"))
        else:
            failures += 1
    if not winners:
        raise RuntimeError("All four training optimizations failed to converge")
    nll, p, status = min(winners, key=lambda a: a[0])
    return dict(
        params=p.tolist(),
        nll=float(nll),
        status=status,
        nfev=nfev,
        nit=nit,
        optimization_successes=successes,
        optimization_failures=failures,
        best_initial_nll=float(min(initial_values)),
        initial_outperformed_fit=bool(min(initial_values) < nll - 1e-07),
    )


class ExperimentStopped(RuntimeError):
    pass


class FitRejected(ValueError):

    def __init__(self, message, stats):
        super().__init__(message)
        self.stats = stats

    def __reduce__(self):
        return (type(self), (str(self), self.stats))


def fit(model, c, y, maxiter=1200):
    check_stop()
    if model not in ADAMS:
        return original_fit(model, c, y, maxiter)
    y = np.ascontiguousarray(y, dtype=float)
    con = constants(c)
    asym = model == ADAMS[1]
    limits = PROFILES[c["static_profile"]]
    bounds = [tuple(limits[k]) for k in ("omega", "gamma", "beta")] + (
        [tuple(limits["delta"])] if asym else []
    )
    mean_log = float(np.log(max(np.mean(y * y), 1e-08)))
    starts = [
        [0.0, 0.1, 0.8],
        [-0.1, 0.04, 0.7],
        [0.1, 0.18, 0.82],
        [0.05 * mean_log, 0.07, 0.95],
        [0.5 * mean_log, 0.5, 0.5],
        [0.1 * mean_log, 1.0, 0.9],
        [0.01 * mean_log, 0.01, 0.99],
        [mean_log, 0.0, 0.0],
    ]
    if asym:
        starts = [p + [d] for p, d in zip(starts, (0.05, 0.1, 0.0, 0.05, 0.5, 0.25, 0.01, 0.0))]

    def loss(p):
        check_stop()
        value = path_nll(model, c, p, y, con)[1]
        return float(value) if np.isfinite(value) else 1000000000000.0

    initial_values = [loss(np.array(p, float)) for p in starts]
    winners = []
    nfev = nit = successes = failures = boundary_rejections = 0
    for initial in starts:
        check_stop()
        try:
            r = minimize(
                loss,
                np.array(initial, float),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": maxiter, "maxls": 100, "ftol": 1e-10},
            )
        except ExperimentStopped:
            raise
        except (ValueError, OverflowError, ZeroDivisionError, FloatingPointError):
            failures += 1
            continue
        nfev += int(r.nfev)
        nit += int(r.nit)
        if r.success and np.isfinite(r.fun) and (r.fun < 10000000000.0):
            successes += 1
            f, _ = path_nll(model, c, r.x, y, con)
            if np.any(np.abs(f) >= 30.0 - 1e-08):
                boundary_rejections += 1
            else:
                winners.append((float(r.fun), r.x))
        else:
            failures += 1
    if not winners:
        raise FitRejected(
            "No converged, interior training fit",
            dict(
                nfev=nfev,
                nit=nit,
                optimization_successes=successes,
                optimization_failures=failures,
                boundary_rejections=boundary_rejections,
                optimization_attempts=8,
            ),
        )
    nll, p = min(winners, key=lambda item: item[0])
    return dict(
        params=p.tolist(),
        nll=nll,
        status="converged_interior",
        nfev=nfev,
        nit=nit,
        optimization_successes=successes,
        optimization_failures=failures,
        boundary_rejections=boundary_rejections,
        optimization_attempts=8,
        best_initial_nll=float(min(initial_values)),
        initial_outperformed_fit=bool(min(initial_values) < nll - 1e-07),
        static_profile=c["static_profile"],
    )
