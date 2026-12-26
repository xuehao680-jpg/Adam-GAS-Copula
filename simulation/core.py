"""第五章模拟重跑：单变量 GAS-Adam 生成与滤波核。

与旧 H18 核的差别只有三处：
1. 增加 kappa（得分混合权重），v 的输入为 (1-kappa)*s^2 + kappa*(s - mhat_prev)^2；
   kappa=0 时逐位退化为旧核。
2. 状态越界一律硬截断并计数，不抛异常；抛异常只用于非有限值。
3. 生成端支持预热期（burn），预热结束后保留对数方差，重置历史矩与计数。

零条件均值，h=exp(f)，新息为单位方差。
"""

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import gammaln

FAMILIES = {"normal": 0, "student_t": 1, "ged": 2}

COLUMNS = (
    "return",
    "f",
    "h",
    "z",
    "log_density",
    "score",
    "clipped_score",
    "m_after",
    "v_after",
    "normalized_score",
    "negative_part",
    "f_next",
    "state_cap_hit",
    "score_cap_hit",
)


@dataclass(frozen=True)
class Parameters:
    omega: float
    beta: float
    gamma: float
    delta: float


@dataclass(frozen=True)
class Settings:
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    kappa: float = 0.0
    score_cap: float = 10.0
    negative_cap: float = 10.0
    state_cap: float = 30.0
    adam: bool = True  # False 时为标准 GAS：更新项直接用原始得分，不做归一化与截断
    smooth_only: bool = False  # True 时只做一阶矩平滑，不除二阶矩（安慰剂设定）


def distribution_constants(family, shape=None):
    if family not in FAMILIES:
        raise ValueError("Unknown innovation family")
    if family == "normal":
        if shape is not None:
            raise ValueError("Normal has no shape parameter")
        return 0, 0.0, 0.0, -0.5 * math.log(2 * math.pi)
    if shape is None or not math.isfinite(shape):
        raise ValueError("Finite shape required")
    if family == "student_t":
        if shape <= 2:
            raise ValueError("Unit-variance Student t requires df>2")
        c = gammaln((shape + 1) / 2) - gammaln(shape / 2) - 0.5 * math.log(math.pi * (shape - 2))
        return 1, float(shape), 0.0, float(c)
    if shape <= 0:
        raise ValueError("GED shape must be positive")
    log_scale = 0.5 * (gammaln(1 / shape) - gammaln(3 / shape))
    c = math.log(shape) - math.log(2) - log_scale - gammaln(1 / shape)
    return 2, float(shape), float(log_scale), float(c)


@njit(cache=True, fastmath=False)
def _density_score(z, f, code, shape, log_scale, constant):
    if code == 0:
        z2 = z * z
        return -0.5 * f + constant - 0.5 * z2, 0.5 * (z2 - 1.0)
    if code == 1:
        z2 = z * z
        return (
            -0.5 * f + constant - 0.5 * (shape + 1) * math.log1p(z2 / (shape - 2)),
            0.5 * ((shape + 1) * z2 / (shape - 2 + z2) - 1.0),
        )
    power = 0.0 if z == 0.0 else math.exp(shape * (math.log(abs(z)) - log_scale))
    return -0.5 * f + constant - power, 0.5 * (shape * power - 1.0)


def log_density_score(value, f, family, shape=None):
    if not all(math.isfinite(x) for x in (value, f)):
        raise ValueError("Nonfinite input")
    const = distribution_constants(family, shape)
    z = value * math.exp(-0.5 * f)
    result = _density_score(z, f, *const)
    if not all(math.isfinite(x) for x in result):
        raise ValueError("Nonfinite density or score")
    return result


def draw_innovations(n, family, shape, seed):
    if not isinstance(n, int) or n <= 0:
        raise ValueError("Positive integer length required")
    code, p, log_scale, _ = distribution_constants(family, shape)
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    if code == 0:
        return rng.standard_normal(n)
    if code == 1:
        return rng.standard_t(p, size=n) * math.sqrt((p - 2) / p)
    magnitude = rng.gamma(shape=1 / p, scale=1.0, size=n) ** (1 / p)
    signs = 2 * rng.integers(0, 2, size=n) - 1
    return math.exp(log_scale) * signs * magnitude


@njit(cache=True, fastmath=False)
def _run(
    values,
    generate,
    omega,
    beta,
    gamma,
    delta,
    b1,
    b2,
    eps,
    kappa,
    cs,
    cd,
    cf,
    code,
    shape,
    log_scale,
    constant,
    f,
    m,
    v,
    elapsed,
    adam,
    smooth_only,
):
    result = np.empty((len(values), 14), dtype=np.float64)
    for i in range(len(values)):
        h = math.exp(f)
        if generate:
            z = values[i]
            r = math.sqrt(h) * z
        else:
            r = values[i]
            z = r / math.sqrt(h)
        lp, s = _density_score(z, f, code, shape, log_scale, constant)
        if not math.isfinite(lp) or not math.isfinite(s):
            raise ValueError("Nonfinite observation density")
        if adam == 1 or smooth_only == 1:
            sc = min(cs, max(-cs, s))
            t = elapsed + i + 1
            # 上一期的修正一阶矩，用于 kappa 混合项；t=1 时按定义取 0。
            mh_prev = 0.0 if i == 0 and elapsed == 0 else m / (1 - b1 ** (t - 1))
            e = sc - mh_prev
            m = b1 * m + (1 - b1) * sc
            v = b2 * v + (1 - b2) * ((1 - kappa) * sc * sc + kappa * e * e)
            mh = m / (1 - b1**t)
            vh = v / (1 - b2**t)
            a = mh if smooth_only == 1 else mh / (math.sqrt(vh) + eps)
        else:
            # 标准 GAS：不归一化、不截断。
            sc = s
            a = s
        d = min(cd, max(-z, 0.0))
        raw = omega + beta * f + gamma * a + delta * d
        if not math.isfinite(raw):
            raise ValueError("Nonfinite updated state")
        nxt = min(cf, max(-cf, raw))
        result[i, 0] = r
        result[i, 1] = f
        result[i, 2] = h
        result[i, 3] = z
        result[i, 4] = lp
        result[i, 5] = s
        result[i, 6] = sc
        result[i, 7] = m
        result[i, 8] = v
        result[i, 9] = a
        result[i, 10] = d
        result[i, 11] = nxt
        result[i, 12] = 1.0 if raw != nxt else 0.0
        result[i, 13] = 1.0 if sc != s else 0.0
        f = nxt
    return result


def path(
    values,
    params,
    family,
    shape=None,
    settings=Settings(),
    *,
    generate=False,
    initial_f=None,
    initial_m=0.0,
    initial_v=0.0,
    elapsed=0
):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Finite nonempty vector required")
    if not math.isfinite(params.beta) or not 0 <= params.beta < 1:
        raise ValueError("Invalid beta")
    if not 0.0 <= settings.kappa <= 1.0:
        raise ValueError("kappa must lie in [0,1]")
    f = params.omega / (1 - params.beta) if initial_f is None else float(initial_f)
    const = distribution_constants(family, shape)
    return _run(
        values,
        bool(generate),
        params.omega,
        params.beta,
        params.gamma,
        params.delta,
        settings.beta1,
        settings.beta2,
        settings.epsilon,
        settings.kappa,
        settings.score_cap,
        settings.negative_cap,
        settings.state_cap,
        *const,
        f,
        float(initial_m),
        float(initial_v),
        int(elapsed),
        1 if settings.adam else 0,
        1 if settings.smooth_only else 0
    )


def simulate(n, params, family, shape, seed, settings=Settings(), burn=0):
    """预热只作用于状态 f，矩递推在保留段起点与估计端同步从零起算。

    两步生成：
    1. 从 f0=omega/(1-beta) 跑 burn 期，只取末期的 f 作为保留段初值，
       目的是消掉初始状态二阶矩的瞬态。
    2. 从该 f 起跑保留段，m=v=0、elapsed=0，与估计端完全一致。

    若把矩递推跨预热期连续推进，生成端与估计端的 a_t 在保留段前约
    1/(1-beta) 期会差一个数量级，δ 与 γ 的估计因此带上人为偏差。
    返回 (returns, initial_f, meta)。
    """
    burn = int(burn)
    if burn <= 0:
        z = draw_innovations(int(n), family, shape, seed)
        p = path(z, params, family, shape, settings, generate=True)
        return (
            p[:, 0],
            float(p[0, 1]),
            dict(
                burn=0,
                state_cap_fraction=float(p[:, 12].mean()),
                score_cap_fraction=float(p[:, 13].mean()),
            ),
        )
    warm_seed = tuple(list(seed) + [7])
    keep_seed = tuple(list(seed) + [8])
    zw = draw_innovations(burn, family, shape, warm_seed)
    pw = path(zw, params, family, shape, settings, generate=True)
    f_burn = float(pw[-1, 11])
    zk = draw_innovations(int(n), family, shape, keep_seed)
    p = path(
        zk,
        params,
        family,
        shape,
        settings,
        generate=True,
        initial_f=f_burn,
        initial_m=0.0,
        initial_v=0.0,
        elapsed=0,
    )
    return (
        p[:, 0],
        f_burn,
        dict(
            burn=burn,
            state_cap_fraction=float(p[:, 12].mean()),
            score_cap_fraction=float(p[:, 13].mean()),
        ),
    )


def nll(values, params, family, shape=None, settings=Settings()):
    return -float(path(values, params, family, shape, settings)[:, 4].sum())
