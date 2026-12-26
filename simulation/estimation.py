"""第五章模拟重跑：单变量估计。

与旧 H18 估计器的差别：
1. kappa 作为固定规格传入，不进入似然。
2. 判据一律作用在平均 NLL 上（与样本量无关）。
3. 优化器报 success 不算数，解没移动判为退化解。
4. 每个候选给主失败码，供汇总归因。
5. 标准误用自然尺度数值 Hessian，不经变换坐标。
"""

import math

import numpy as np
from scipy.optimize import minimize

from simulation.core import Parameters, Settings, path

OPTIONS = dict(maxiter=1000, maxfun=30000, maxls=40, maxcor=10, ftol=1e-12, gtol=1e-6)
STEPS = (1e-4, 3e-5, 1e-5)
LOW = np.array([-30.0, 0.0, 1e-8, 0.0])
HIGH = np.array([30.0, 0.999, 5.0, 5.0])
DEGENERATE_TOL = 1e-8


class EvaluationFailure(ValueError):
    pass


def canonical_family(family):
    if family in ("student_t", "student_t5", "student_t8", "t5", "t8"):
        return "student_t"
    if family in ("normal", "ged"):
        return family
    raise ValueError("Unknown family")


def names(family, fix_delta=False):
    base = ["f_init", "beta", "gamma"] + ([] if fix_delta else ["delta"])
    return base + ([] if family == "normal" else ["shape"])


def decode(u, family, fix_delta=False):
    family = canonical_family(family)
    u = np.asarray(u, dtype=float)
    if (
        u.shape != (len(names(family, fix_delta)),)
        or not np.isfinite(u).all()
        or np.any((u < 0) | (u > 1))
    ):
        raise EvaluationFailure("Search coordinate outside [0,1]")
    f, b, g = LOW[:3] + u[:3] * (HIGH[:3] - LOW[:3])
    d = 0.0 if fix_delta else float(LOW[3] + u[3] * (HIGH[3] - LOW[3]))
    k = 3 if fix_delta else 4
    shape = None
    if family == "student_t":
        shape = 2 + math.exp(math.log(0.05) + u[k] * (math.log(48) - math.log(0.05)))
    if family == "ged":
        shape = math.exp(math.log(1.05) + u[k] * (math.log(10) - math.log(1.05)))
    return dict(
        f_init=float(f),
        omega=float((1 - b) * f),
        beta=float(b),
        gamma=float(g),
        delta=float(d),
        shape=shape,
    )


def encode(f_init, beta, gamma, delta, shape, family, fix_delta=False):
    family = canonical_family(family)
    raw = [f_init, beta, gamma] if fix_delta else [f_init, beta, gamma, delta]
    lo = LOW[:3] if fix_delta else LOW
    hi = HIGH[:3] if fix_delta else HIGH
    u = list((np.array(raw) - lo) / (hi - lo))
    if family == "student_t":
        u.append((math.log(shape - 2) - math.log(0.05)) / (math.log(48) - math.log(0.05)))
    if family == "ged":
        u.append((math.log(shape) - math.log(1.05)) / (math.log(10) - math.log(1.05)))
    return np.array(u)


def starting_points(returns, family, fix_delta=False):
    family = canonical_family(family)
    r = np.asarray(returns, dtype=float)
    q = float(np.mean(r * r))
    if not math.isfinite(q) or q <= 0:
        raise EvaluationFailure("Observed mean squared return is not finite positive")
    b0 = float(np.clip(math.log(q), -28, 28))
    specs = [
        (b0, 0.5, 0.05, 0, 4, 1.2),
        (float(np.clip(b0 - 1, -29, 29)), 0.8, 0.2, 0.1, 10, 2),
        (float(np.clip(b0 + 1, -29, 29)), 0.95, 0.5, 0.3, 20, 3),
        (float(np.clip(b0 - 2, -29, 29)), 0.99, 1, 0.05, 35, 5),
        (float(np.clip(b0 + 2, -29, 29)), 0.2, 0.1, 0.6, 3, 1.8),
    ]
    return [
        encode(
            f,
            b,
            g,
            d,
            nu if family == "student_t" else k if family == "ged" else None,
            family,
            fix_delta,
        )
        for f, b, g, d, nu, k in specs
    ]


def stencil(u, j, h, order):
    if u[j] >= ((2 if order == 5 else 1) * h) and u[j] <= 1 - ((2 if order == 5 else 1) * h):
        return ([-2, -1, 1, 2], [1, -8, 8, -1], 12 * h) if order == 5 else ([-1, 1], [-1, 1], 2 * h)
    if u[j] + 2 * h <= 1:
        return [0, 1, 2], [-3, 4, -1], 2 * h
    if u[j] - 2 * h >= 0:
        return [0, -1, -2], [3, -4, 1], 2 * h
    raise EvaluationFailure("No feasible stencil")


class Objective:
    def __init__(
        self,
        returns,
        family,
        kappa,
        adam=True,
        fix_delta=False,
        smooth_only=False,
        beta1=0.9,
        beta2=0.999,
    ):
        self.r = np.asarray(returns, dtype=float)
        self.family = canonical_family(family)
        self.settings = Settings(
            beta1=float(beta1),
            beta2=float(beta2),
            kappa=float(kappa),
            adam=bool(adam),
            smooth_only=bool(smooth_only),
        )
        self.fix_delta = bool(fix_delta)
        self.calls = 0

    def evaluate(self, u):
        self.calls += 1
        try:
            n = decode(u, self.family, self.fix_delta)
            params = Parameters(n["omega"], n["beta"], n["gamma"], n["delta"])
            p = path(
                self.r,
                params,
                self.family,
                n["shape"],
                self.settings,
                initial_f=n["f_init"],
                initial_m=0.0,
                initial_v=0.0,
                elapsed=0,
            )
            if not np.isfinite(p).all():
                raise EvaluationFailure("Nonfinite full path")
            mean = -float(p[:, 4].mean())
            if not math.isfinite(mean):
                raise EvaluationFailure("Nonfinite mean NLL")
            return mean, p
        except Exception as exc:
            raise EvaluationFailure(str(exc)) from exc

    def value(self, u):
        return self.evaluate(u)[0]


def feasible_gradient(value, u, h=1e-6):
    u = np.asarray(u, dtype=float)
    g = []
    for j in range(len(u)):
        shifts, coeffs, den = stencil(u, j, h, 3)
        vals = []
        for shift in shifts:
            v = u.copy()
            v[j] += shift * h
            z = float(value(v))
            if not math.isfinite(z):
                raise EvaluationFailure("Nonfinite gradient neighbour")
            vals.append(z)
        derivative = float(np.dot(coeffs, vals) / den)
        if not math.isfinite(derivative):
            raise EvaluationFailure("Nonfinite finite difference")
        g.append(derivative)
    return np.array(g)


def local_check(objective, u):
    """三步步长：投影映射 ≤1e-4、梯度分歧 ≤5e-4、邻域无可检测下降。"""
    u = np.asarray(u, dtype=float)
    base, _ = objective.evaluate(u)
    grads, projected, codes = [], [], []
    try:
        for h in STEPS:
            g = feasible_gradient(objective.value, u, h)
            grads.append(g)
            projected.append(float(np.max(np.abs(u - np.clip(u - g, 0, 1)))))
    except Exception as exc:
        codes.append(("INF_STEP_DIVERGE", str(exc)[:120]))
        return dict(passed=False, codes=codes, gradient=None)

    disagreement = float(np.max(np.ptp(np.asarray(grads), axis=0)))
    maximum = max(projected)
    descending = False
    h = STEPS[0]
    for j in range(len(u)):
        for sign in (-1, 1):
            v = u.copy()
            v[j] = min(1.0, max(0.0, v[j] + sign * h))
            if v[j] == u[j]:
                continue
            try:
                if base - float(objective.value(v)) > 1e-7 * (1 + abs(base)):
                    descending = True
            except Exception:
                pass
    if maximum > 1e-4:
        codes.append(("SCI_NO_DESCENT", f"projected_mapping={maximum:.3e}"))
    if disagreement > 5e-4:
        codes.append(("SCI_IDENT_UNRESOLVED", f"gradient_disagreement={disagreement:.3e}"))
    if descending:
        codes.append(("SCI_NO_DESCENT", "detectable_descent_in_neighbourhood"))
    return dict(
        passed=bool(not codes),
        codes=codes,
        gradient=float(np.max(np.abs(grads[0]))),
        projected_mapping=maximum,
        gradient_disagreement=disagreement,
    )


def standard_errors(objective, u, natural):
    """自然尺度数值 Hessian 的逆，除以 n。失败返回 None 与码。"""
    family = objective.family
    fix_delta = objective.fix_delta
    keys = [k for k in ("f_init", "beta", "gamma", "delta", "shape") if natural.get(k) is not None]
    x0 = np.array([natural[k] for k in keys], dtype=float)
    n = len(objective.r)
    m = len(x0)

    def eval_natural(x):
        d = dict(natural)
        for k, val in zip(keys, x):
            d[k] = val
        d["omega"] = (1 - d["beta"]) * d["f_init"]
        uu = encode(
            d["f_init"], d["beta"], d["gamma"], d["delta"], d.get("shape"), family, fix_delta
        )
        return float(objective.value(uu))

    hess = np.zeros((m, m))
    step = np.array([1e-3] * m)
    try:
        base = float(objective.value(u))
        for i in range(m):
            for j in range(i, m):
                ei = np.zeros(m)
                ei[i] = step[i]
                ej = np.zeros(m)
                ej[j] = step[j]
                fpp = eval_natural(x0 + ei + ej)
                fpm = eval_natural(x0 + ei - ej)
                fmp = eval_natural(x0 - ei + ej)
                fmm = eval_natural(x0 - ei - ej)
                hess[i, j] = hess[j, i] = (fpp - fpm - fmp + fmm) / (4 * step[i] * step[j])
        eig = np.linalg.eigvalsh(hess)
        cond = float(eig[-1] / max(eig[0], 1e-300))
        if not np.isfinite(hess).all():
            return None, ("INF_HESS_NONPD", "nonfinite_hessian")
        if eig[0] <= 0:
            return None, ("INF_HESS_NONPD", f"min_eig={eig[0]:.3e}")
        if cond > 1e8:
            return None, ("INF_HESS_COND", f"cond={cond:.3e}")
        cov = np.linalg.inv(hess) / n
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
        if not np.isfinite(se).all():
            return None, ("INF_SE_UNSTABLE", "nonfinite_se")
        return dict(keys=keys, theta=x0.tolist(), se=se.tolist(), base_mean_nll=base), None
    except Exception as exc:
        return None, ("INF_HESS_NONPD", str(exc)[:120])


def fit(
    returns,
    family,
    kappa,
    primary_code=None,
    adam=True,
    fix_delta=False,
    smooth_only=False,
    diagnostics=True,
    beta1=0.9,
    beta2=0.999,
):
    family = canonical_family(family)
    r = np.asarray(returns, dtype=float)
    out = dict(
        family=family,
        kappa=float(kappa),
        observations=int(len(r)),
        candidates=[],
        status=None,
        code=None,
        selected=None,
    )
    try:
        starts = starting_points(r, family, fix_delta)
    except Exception as exc:
        out.update(status="REJECTED", code="RUN_OPT_ERROR", reason=str(exc)[:200])
        return out

    for index, start in enumerate(starts, 1):
        obj = Objective(
            r,
            family,
            kappa,
            adam=adam,
            fix_delta=fix_delta,
            smooth_only=smooth_only,
            beta1=beta1,
            beta2=beta2,
        )
        last = start.copy()
        rec = dict(start_id=index, initial_u=start.tolist())

        def jac(u):
            nonlocal last
            last = np.asarray(u, dtype=float).copy()
            return feasible_gradient(obj.value, u)

        try:
            initial = float(obj.value(start))
            res = minimize(
                obj.value,
                start,
                method="L-BFGS-B",
                jac=jac,
                bounds=[(0.0, 1.0)] * len(start),
                options=OPTIONS.copy(),
            )
            terminal = np.asarray(res.x, dtype=float)
            moved = float(np.max(np.abs(terminal - start)))
            rec.update(
                optimizer_success=bool(res.success),
                nit=int(res.nit),
                nfev=int(res.nfev),
                moved=moved,
                final_mean_nll=float(res.fun),
                initial_mean_nll=initial,
            )
            if moved < DEGENERATE_TOL:
                rec.update(usable=False, code="SCI_NO_DESCENT", note="solution_did_not_move")
                out["candidates"].append(rec)
                continue
        except Exception as exc:
            rec.update(
                optimizer_success=False, usable=False, code="RUN_OPT_ERROR", note=str(exc)[:160]
            )
            out["candidates"].append(rec)
            continue

        natural = decode(terminal, family, fix_delta)
        if not diagnostics:
            rec.update(natural=natural, usable=True, code=None)
            out["candidates"].append(rec)
            continue
        check = local_check(obj, terminal)
        rec.update(natural=natural, local_check=check)
        if not check["passed"]:
            rec.update(usable=False, code=check["codes"][0][0], note=check["codes"][0][1])
        else:
            rec.update(usable=True, code=None)
        out["candidates"].append(rec)

    usable = sorted(
        [c for c in out["candidates"] if c.get("usable")],
        key=lambda c: (c["final_mean_nll"], c["start_id"]),
    )
    if not usable:
        codes = [c.get("code") for c in out["candidates"]]
        out.update(
            status="REJECTED", code=primary_code or (codes[0] if codes else "SCI_NO_DESCENT")
        )
        return out

    best = usable[0]
    if diagnostics:
        se, se_err = standard_errors(
            Objective(
                r,
                family,
                kappa,
                adam=adam,
                fix_delta=fix_delta,
                smooth_only=smooth_only,
                beta1=beta1,
                beta2=beta2,
            ),
            encode(
                best["natural"]["f_init"],
                best["natural"]["beta"],
                best["natural"]["gamma"],
                best["natural"]["delta"],
                best["natural"].get("shape"),
                family,
                fix_delta,
            ),
            best["natural"],
        )
    else:
        se, se_err = None, None
    out.update(
        status="OK",
        code=None,
        selected=best,
        standard_error=se,
        se_code=se_err[0] if se_err else None,
        se_note=se_err[1] if se_err else None,
        usable_starts=len(usable),
    )
    return out
