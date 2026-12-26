"""Independent gradient and state checks for local Copula fits."""

from __future__ import annotations
from pathlib import Path
import importlib.util
import math
import sys
from .common import R, read, check_stop

HERE = Path(__file__).resolve().parent
if Path(R).resolve() != HERE:
    raise RuntimeError("remaining122 validation imported with another branch common/budget")
MODELS = ("gas_adam_relax", "gas_adam_downside_relax")
STEPS = (3e-6, 1e-6, 5e-7, 3e-7)
SIZES = (4096, 16384, 65536)
SEEDS = (20260808, 20260809, 20260810)
VERSION = "local_three_dynamic_analytic_v1"
np = pd = ext = reference = None


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _libraries():
    global np, pd, ext, reference
    check_stop()
    if reference is not None:
        return
    import numpy as numpy_module
    import pandas as pandas_module
    from . import copula_extension as extension_module
    from . import reference as reference_module

    require(
        Path(extension_module.__file__).resolve().parent == HERE,
        "Copied recursion must resolve inside local comparison namespace",
    )
    extension_module._load_math(check_stop)
    np, pd, ext, reference = numpy_module, pandas_module, extension_module, reference_module
    reference.np, reference.extension = np, ext
    check_stop()


def _bounds(model):
    require(model in MODELS, "Out-of-scope new model")
    base = ((-10.0, 10.0), (-0.995, 0.995), (1e-8, 5.0))
    return base + ((0.0, 5.0),) if model == MODELS[1] else base


def _case(case):
    """Normalize either the manifest cell or the old worker's resolved cell."""
    cell = case.get("source_manifest_record", case)
    family_key = cell.get("family_key", cell["family"])
    if family_key == "student_t":
        family_key = "student_t_df_" + str(int(float(cell["df"])))
    family_class = cell.get(
        "family_class", "student_t" if family_key.startswith("student_t_df_") else family_key
    )
    require(family_class in ("gaussian", "student_t", "clayton"), "Unknown fixed Copula family")
    result = dict(cell, family=family_key, family_class=family_class)
    return result


def _csv(path, **kwargs):
    check_stop()
    frame = pd.read_csv(path, float_precision="round_trip", **kwargs)
    check_stop()
    return frame


def _close(actual, expected, atol=2e-9, rtol=1e-10):
    check_stop()
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)


def _calibration(cell):
    if "calibration_frame" in cell:
        frame = cell["calibration_frame"]
        require(
            len(frame) == cell["calibration_rows"] and frame.date.dt.year.max() <= cell["year"] - 4,
            "invalid prefix",
        )
        metadata = {"calibration_end": str(frame.date.max().date())}
    else:
        from .data_layer import load_case

        frame, metadata = load_case(cell, calibration_only=True)
    uv = frame[["pit_a", "pit_b"]].to_numpy(float)
    z = frame[["z_a", "z_b"]].to_numpy(float)
    return (
        ext.prepare(uv, cell["family_class"], cell["df"], budget_guard=check_stop),
        z,
        len(frame),
        metadata["calibration_end"],
    )


def _stencil(value, lo, hi, h):
    if lo <= value - 2 * h and value + 2 * h <= hi:
        return (-2, -1, 0, 1, 2), tuple(c / 12.0 for c in (1.0, -8.0, 0.0, 8.0, -1.0))
    if value + 4 * h <= hi:
        return (0, 1, 2, 3, 4), tuple(c / 12.0 for c in (-25.0, 48.0, -36.0, 16.0, -3.0))
    if lo <= value - 4 * h:
        return (0, -1, -2, -3, -4), tuple(c / 12.0 for c in (25.0, -48.0, 36.0, -16.0, 3.0))
    raise ValueError("No feasible fixed physical five-point stencil")


def _activity(path):
    scores, caps = path["score"], path["caps"]
    flags = np.where(scores > caps, 1, np.where(scores < -caps, -1, 0))
    near = bool(
        np.any(np.abs(np.abs(scores) - caps) <= 64.0 * np.finfo(float).eps * np.maximum(1.0, caps))
    )
    return flags, near


def _project(vector, lower, upper, bounds):
    left, right = [], []
    for value, low, high, (lo, hi) in zip(vector, lower, upper, bounds, strict=True):
        if value <= lo + 1e-7:
            low, high = min(float(low), 0.0), min(float(high), 0.0)
        elif value >= hi - 1e-7:
            low, high = max(float(low), 0.0), max(float(high), 0.0)
        left.append(float(low))
        right.append(float(high))
    return np.asarray(left), np.asarray(right)


def validate_calibration(
    case, model, params, expected_nll, analytic_gradient, optimizer_success=True, all_scales=True
):
    """Return a fixed-parameter certificate; scientific failure returns passed=False.

    all_scales is retained in the API but may not disable any of the four frozen
    scales. Gradients and 0.001 thresholds always refer to physical total NLL.
    """
    _libraries()
    require(all_scales is True, "All four fixed local scales are mandatory")
    cell, bounds = _case(case), _bounds(model)
    x, analytic = np.asarray(params, dtype=float), np.asarray(analytic_gradient, dtype=float)
    require(
        x.shape == analytic.shape == (len(bounds),)
        and np.isfinite(x).all()
        and np.isfinite(analytic).all()
        and all(lo <= value <= hi for value, (lo, hi) in zip(x, bounds, strict=True)),
        "Invalid physical endpoint/gradient",
    )
    require(math.isfinite(float(expected_nll)), "Finite reported calibration total NLL is required")
    prepared, z, ncal, end = _calibration(cell)
    result = dict(
        passed=False,
        validation_version=VERSION,
        model=model,
        parameters=x.tolist(),
        partner=cell["partner"],
        year=int(cell["year"]),
        family=cell["family"],
        calibration_rows=ncal,
        calibration_end=end,
        relative_steps=list(STEPS),
        analytic_gradient=analytic.tolist(),
        reasons=[],
        optimizations_started=0,
        qmc_generated=0,
        validation_test_numeric_rows_read=0,
        rigorous_error_bound=False,
    )
    cache = {}

    def fixed(vector):
        check_stop()
        key = tuple(map(float, vector))
        if key not in cache:
            require(
                all(lo <= value <= hi for value, (lo, hi) in zip(key, bounds, strict=True)),
                "Fixed physical perturbation outside bounds",
            )
            path = reference.reference(prepared, z, model, key)
            flags, near = _activity(path)
            cache[key] = dict(
                path=path,
                flags=flags,
                near=near,
                margin=float(np.min(20.0 - np.abs(path["states"][:, 0]))),
            )
        return cache[key]

    try:
        baseline = fixed(x)
        nll = -float(baseline["path"]["ld"].sum())
        result["calibration_nll"] = nll
        result["state_boundary_distance"] = baseline["margin"]
        if not optimizer_success:
            result["reasons"].append("OPTIMIZER_NOT_SUCCESSFUL")
        if abs(nll - float(expected_nll)) > 1e-9 * (1.0 + abs(nll)):
            result["reasons"].append("TOTAL_NLL_REPLAY_MISMATCH")
        if baseline["margin"] < 0.001:
            result["reasons"].append("CALIBRATION_STATE_MARGIN")
        if baseline["near"]:
            result["reasons"].append("BASE_NEAR_SCORE_CLIP_KINK")
        base_ld = baseline["path"]["ld"].astype(np.longdouble)
        scales = []
        for relative in STEPS:
            check_stop()
            gradient, rounding = [], []
            for i, (lo, hi) in enumerate(bounds):
                h = relative * max(1.0, abs(x[i]))
                offsets, weights = _stencil(x[i], lo, hi, h)
                daily = np.zeros(len(z), dtype=np.longdouble)
                numerator = np.longdouble(0.0)
                for offset, weight in zip(offsets, weights, strict=True):
                    vector = x.copy()
                    vector[i] += offset * h
                    item = fixed(vector)
                    ld = item["path"]["ld"].astype(np.longdouble)
                    daily += np.longdouble(weight) * (ld - base_ld)
                    numerator += abs(np.longdouble(weight)) * np.sum(
                        np.abs(ld) + np.abs(base_ld), dtype=np.longdouble
                    )
                gradient.append(float(-np.sum(daily, dtype=np.longdouble) / np.longdouble(h)))
                rounding.append(float(64.0 * np.finfo(float).eps * numerator / np.longdouble(h)))
            scales.append(dict(relative_h=relative, gradient=gradient, roundoff_allowance=rounding))
        changed = sum(
            int(np.count_nonzero(item["flags"] != baseline["flags"])) for item in cache.values()
        )
        near = sum(bool(item["near"]) for item in cache.values())
        if changed:
            result["reasons"].append("LOCAL_SCORE_CLIP_ACTIVITY_CHANGED")
        if near:
            result["reasons"].append("LOCAL_SCORE_CLIP_NEAR_KINK")
        if any(item["margin"] <= 0.0 for item in cache.values()):
            result["reasons"].append("FIXED_PATH_STATE_DOMAIN")
        gradients = np.asarray([s["gradient"] for s in scales[-3:]])
        finest, span = gradients[-1], np.ptp(gradients, axis=0)
        error = 4.0 * span + np.max(
            np.asarray([s["roundoff_allowance"] for s in scales[-3:]]), axis=0
        )
        stable = span <= 1e-4 + 0.01 * np.abs(finest)
        low, high = _project(x, finest - error, finest + error, bounds)
        analytic_projected, _ = _project(x, analytic, analytic, bounds)
        envelope = float(np.max(np.maximum(np.abs(low), np.abs(high))))
        analytic_kkt = float(np.max(np.abs(analytic_projected)))
        agrees = bool(np.all(np.abs(analytic - finest) <= error + 1e-7))
        if not np.all(stable):
            result["reasons"].append("LOCAL_SCALES_UNSTABLE")
        if not agrees:
            result["reasons"].append("ANALYTIC_OUTSIDE_LOCAL_FD_ERROR")
        if envelope > 0.001 or analytic_kkt > 0.001:
            result["reasons"].append("PROJECTED_TOTAL_NLL_GRADIENT_ABOVE_001")
        result.update(
            scales=scales,
            finest_gradient=finest.tolist(),
            empirical_coordinate_error=error.tolist(),
            empirical_kkt_envelope=envelope,
            analytic_projected_kkt=analytic_kkt,
            coordinate_stability=stable.tolist(),
            analytic_inside_fd_error=agrees,
            score_clip_activity_change_count=changed,
            near_score_clip_count=near,
            fixed_vectors=len(cache),
            empirical_error_is_not_certified_bound=True,
        )
        result["passed"] = not result["reasons"]
    except (ValueError, FloatingPointError, OverflowError) as exc:
        result["reasons"].append("INVALID_INDEPENDENT_CALIBRATION_REPLAY: " + repr(exc))
    check_stop()
    return result


def validate_case(folder, case, model):
    """Fixed-parameter online check of complete local states and CoVaR.

    Final independent review.py remains a separate prerequisite for use in
    the manuscript; this function does not perform fitting or QMC.
    """
    _libraries()
    from .data_layer import load_case
    from scipy.stats import norm, t, gennorm
    from scipy.special import gammaln

    folder, cell = Path(folder), _case(case)
    fit = read(folder / "fit.json")
    require(
        fit["status"] == "FIT_AND_REPLAY_PASS" and fit["model"] == model,
        "Online check requires this accepted full-path fit",
    )
    certificate = read(folder / "calibration_validation.json")
    require(
        certificate["passed"] is True
        and certificate["parameters"] == fit["parameters"]
        and certificate["validation_version"] == VERSION,
        "Missing exact calibration certificate",
    )
    data, meta = load_case(cell)
    path, state = _csv(folder / "path.csv.gz"), _csv(folder / "state_path.csv.gz")
    require(path[["date", "role"]].equals(data[["date", "role"]]), "Output calendar/roles differ")
    for name in data.columns.difference(["date", "role"]):
        _close(path[name], data[name], atol=0, rtol=0)
    prep = ext.prepare(
        data[["pit_a", "pit_b"]].to_numpy(float),
        cell["family_class"],
        cell["df"],
        budget_guard=check_stop,
    )
    full = reference.reference(prep, data[["z_a", "z_b"]].to_numpy(float), model, fit["parameters"])
    _close(state[["g", "m", "v", "step"]], full["states"])
    np.testing.assert_array_equal(state.step, np.arange(len(data) + 1))
    for i, name in enumerate(("g", "m", "v", "step")):
        _close(path[name + "_before"], full["states"][:-1, i])
        _close(path[name + "_after"], full["states"][1:, i])
    for name, field in (
        ("dependence_before_return", "dependence"),
        ("log_copula_density", "ld"),
        ("score", "score"),
        ("clipped_score", "clipped"),
        ("score_cap", "caps"),
        ("downside_signal", "signals"),
        ("shock_flag", "shocks"),
    ):
        _close(path[name], full[field])
    _close(path.joint_log_density, full["ld"] + data.log_density_a + data.log_density_b)
    counts = meta["role_counts"]
    for role, endpoint in (
        ("calibration", counts["calibration"]),
        ("validation", counts["calibration"] + counts["validation"]),
        ("test", len(data)),
    ):
        _close(fit[role + "_terminal_state"], full["states"][endpoint])
        _close(fit["mean_losses"][role], -float(full["ld"][data.role.eq(role).to_numpy()].mean()))
    test = path.loc[path.role.eq("test")].reset_index(drop=True)
    cv = _csv(folder / "covar.csv.gz")
    require(
        len(cv) == 2 * len(test) and set(cv.alpha.unique()) == {0.01, 0.05},
        "Incomplete CoVaR scenario grid",
    )
    ident = meta["margin_identities"]["b"]
    shape, dist = float(ident["shape"]), ident["distribution"]

    def marginal_cdf(values):
        if dist == "normal":
            return norm.cdf(values)
        if dist in ("t", "student_t") and shape > 2:
            return t.cdf(values / np.sqrt((shape - 2) / shape), shape)
        if dist == "ged" and shape > 0:
            return gennorm.cdf(
                values / np.exp(0.5 * (gammaln(1 / shape) - gammaln(3 / shape))), shape
            )
        raise ValueError("Invalid marginal identity for independent CoVaR check")

    errors = []
    for alpha in (0.01, 0.05):
        group = cv.loc[cv.alpha.eq(alpha)].reset_index(drop=True)
        require(group.date.equals(test.date), "CoVaR target dates differ")
        sd, mu, dep = (
            np.sqrt(test.h_b.to_numpy(float)),
            test.mu_b.to_numpy(float),
            test.dependence_before_return.to_numpy(float),
        )
        _close(group.conditional_sd_partner, sd)
        _close(group.conditional_mean_partner, mu)
        _close(group.dependence_before_return, dep)
        _close(
            group.delta_covar, group.covar_distress - group.covar_baseline, atol=1e-12, rtol=1e-12
        )
        _close(group.standardized_delta, group.delta_covar / sd, atol=1e-12, rtol=1e-12)
        for u, name in ((alpha, "distress"), (0.5, "baseline")):
            v = marginal_cdf((group["covar_" + name].to_numpy(float) - mu) / sd)
            _close(v, group["conditional_probability_" + name], atol=2e-10, rtol=2e-8)
            if cell["family_class"] == "gaussian":
                conditional = norm.cdf((norm.ppf(v) - dep * norm.ppf(u)) / np.sqrt(1 - dep * dep))
            elif cell["family_class"] == "student_t":
                nu, x = float(cell["df"]), t.ppf(u, float(cell["df"]))
                conditional = t.cdf(
                    (t.ppf(v, nu) - dep * x) / np.sqrt((nu + x * x) * (1 - dep * dep) / (nu + 1)),
                    nu + 1,
                )
            else:
                # Independent log-domain form of dC(u,v)/du.
                a, b = -dep * np.log(u), -dep * np.log(v)
                scale = np.maximum(a, b)
                logsumminus = scale + np.log(np.exp(a - scale) + np.exp(b - scale) - np.exp(-scale))
                conditional = np.exp((-dep - 1) * np.log(u) + (-1 - 1 / dep) * logsumminus)
            error = float(np.max(np.abs(conditional - alpha)))
            require(error <= 2e-8, "Independent point-conditional CoVaR inversion failed")
            errors.append(error)
    check_stop()
    return dict(
        passed=True,
        model=model,
        parameters=fit["parameters"],
        independent_python_state_replay=True,
        role_counts=counts,
        max_state_error=float(
            np.max(np.abs(state[["g", "m", "v", "step"]].to_numpy() - full["states"]))
        ),
        maximum_conditional_cdf_error=max(errors),
        optimizations_started=0,
        qmc_generated=0,
        final_independent_review_required=True,
    )
