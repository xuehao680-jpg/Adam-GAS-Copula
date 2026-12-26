"""Separate Python state recurrence; fixed parameters only, no fitting."""

import math
from .common import check_stop

MODELS = ("gas_adam_relax", "gas_adam_downside_relax")
np = extension = None


def need(c, m):
    if not c:
        raise ValueError(m)


def reference(prepared, z, model, parameters):
    """Independent Python recurrence; reuse only the legacy density identities.

    Does not call extension.replay, replay_reference, _gradient, _projected or fit.
    All density coordinates and input residuals are the frozen historical sources.
    """
    check_stop()
    fid, df, coords = prepared
    gbar, beta, gamma = map(float, parameters[:3])
    delta = float(parameters[3]) if model == MODELS[1] else 0.0
    g, m, v, count = gbar, 0.0, 0.0, 0
    states = [(g, m, v, count)]
    dep, ld, score, clipped, caps, signals, shocks = ([] for _ in range(7))
    density = (
        extension._MATH._clayton_log_density_score.py_func
        if fid == 2
        else extension._MATH._elliptical_log_density_score.py_func
    )
    for i, (point, residual) in enumerate(zip(coords, z, strict=True)):
        if i % 64 == 0:
            check_stop()
        if fid == 2:
            dependence = 1e-4 + math.log1p(math.exp(g))
            log_density, q = density(float(point[0]), float(point[1]), g)
        else:
            dependence = 0.995 * math.tanh(g)
            log_density, q = density(
                float(point[0]), float(point[1]), g, -1.0 if fid == 0 else float(df)
            )
        shock = max(abs(float(residual[0])), abs(float(residual[1]))) > 4.0
        cap = 50.0 if shock else 10.0
        used = min(cap, max(-cap, q))
        signal = (
            min(max(-float(residual[0]), 0.0), max(-float(residual[1]), 0.0), 10.0)
            if model == MODELS[1]
            else 0.0
        )
        count += 1
        m = 0.9 * m + (1.0 - 0.9) * used
        v = 0.999 * v + (1.0 - 0.999) * used * used
        innovation = (m / (1.0 - 0.9**count)) / (math.sqrt(v / (1.0 - 0.999**count)) + 1e-8)
        next_g = (1.0 - beta) * gbar + beta * g + gamma * innovation + delta * signal
        if not math.isfinite(next_g) or not -20.0 <= next_g <= 20.0:
            raise FloatingPointError("Reference transition outside original state domain")
        dep.append(dependence)
        ld.append(log_density)
        score.append(q)
        clipped.append(used)
        caps.append(cap)
        signals.append(signal)
        shocks.append(shock)
        g = next_g
        states.append((g, m, v, count))
    result = dict(
        states=np.asarray(states),
        dependence=np.asarray(dep),
        ld=np.asarray(ld),
        score=np.asarray(score),
        clipped=np.asarray(clipped),
        caps=np.asarray(caps),
        signals=np.asarray(signals),
        shocks=np.asarray(shocks),
    )
    need(all(np.isfinite(a).all() for a in result.values()), "Nonfinite reference output")
    check_stop()
    return result
