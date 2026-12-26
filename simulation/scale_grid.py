"""峰度时变强度的扫描 + 更新方式的六种设定对照。

    因子：峰度时变强度 sigma_s ∈ {0, 0.03, 0.075, 0.15, 0.25}
          杠杆效应 ∈ {无, 强}
          更新方式六种设定：原始 / 平滑 / 归一化，各配有无下行项

目的：把“峰度时变有没有用”从两点的二分说法，变成一条随强度变化的曲线；
      并在同一批路径上把“归一化”与“平滑”分开。

    r_t = sqrt(h_t) * s_t * eps_t，h 的递推用潜在收益 u_t = sqrt(h_t)*eps_t
    log s_t = phi_s log s_{t-1} + sigma_s eta_t，E[s_t]=1，E[s_t^2]=exp(var_s)

真实条件方差取 Var(r_t|F_{t-1}) = h_t * E[s_t^2|F_{t-1}]，
不能用 h_t 代替：后者漏掉了乘性尺度过程这一成分，会让评价对象与模型拟合的对象错位。
"""

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if not __package__:
    sys.path.insert(0, os.path.dirname(HERE))
ROOT = os.environ.get(
    "GAS_SIM_OUTPUT", os.path.join(os.path.dirname(HERE), "outputs", "simulation")
)
OUT = os.path.join(ROOT, "scale_grid")
os.makedirs(OUT, exist_ok=True)

ENTROPY = 20261020
BURN = 500
N_OBS = 1500
REPS = 400
NU = 6.0
RHO = 0.985
BETA = 0.93
PHI_S = 0.98

SIGMAS = [0.0, 0.03, 0.075, 0.15, 0.25]
LEVERS = [0.0, 0.7]

ARMS = [
    ("原始", False, True, False),
    ("原始+下行", False, False, False),
    ("平滑", False, True, True),
    ("平滑+下行", False, False, True),
    ("归一化", True, True, False),
    ("归一化+下行", True, False, False),
]


def coefficients(share):
    target = RHO - BETA
    alpha = target / (1.0 + share / (2.0 * (1.0 - share))) if share < 1 else 0.0
    gamma = share * alpha / (1.0 - share) if share < 1 else 2.0 * target
    return (1.0 - RHO) * 1.0, alpha, gamma


def path(n, share, sigma_s, seed):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    eps = rng.standard_t(NU, size=n) * math.sqrt((NU - 2) / NU)
    omega, alpha, gamma = coefficients(share)
    if sigma_s > 0:
        var_s = sigma_s**2 / (1 - PHI_S**2)
        eta = rng.standard_normal(n)
        kappa = np.empty(n)
        kappa[0] = math.sqrt(var_s) * rng.standard_normal()
        for i in range(1, n):
            kappa[i] = PHI_S * kappa[i - 1] + sigma_s * eta[i]
        s = np.exp(kappa - 0.5 * var_s)
    else:
        s = np.ones(n)
    h = np.empty(n)
    u = np.empty(n)
    r = np.empty(n)
    h[0] = 1.0
    u[0] = math.sqrt(h[0]) * eps[0]
    r[0] = u[0] * s[0]
    for t in range(1, n):
        prev = u[t - 1]
        h[t] = (
            omega
            + alpha * prev * prev
            + (gamma * prev * prev if prev < 0 else 0.0)
            + BETA * h[t - 1]
        )
        u[t] = math.sqrt(h[t]) * eps[t]
        r[t] = u[t] * s[t]
    # 观测收益的条件方差 Var(r_t|F_{t-1}) = h_t * E[s_t^2|F_{t-1}]
    if sigma_s > 0:
        mfac = np.empty(n)
        mfac[0] = math.exp(var_s)
        for t in range(1, n):
            mfac[t] = math.exp(2 * PHI_S * kappa[t - 1] + 2 * sigma_s**2 - var_s)
    else:
        mfac = np.ones(n)
    return r, h * mfac


def one(args):
    sigma_s, share, rep = args
    from simulation import core
    from simulation import estimation
    from simulation.core import Parameters, Settings, path as gas_path

    seed = (ENTROPY, 13, int(round(share * 100)), int(round(sigma_s * 1000)), rep)
    r_all, h_all = path(N_OBS + BURN, share, sigma_s, seed)
    returns = r_all[BURN:]
    h_true = h_all[BURN:]
    r2 = returns**2

    rows = []
    for name, adam, fix_delta, smooth in ARMS:
        t1 = time.time()
        try:
            fit = estimation.fit(
                returns, "student_t", kappa=0.0, adam=adam, fix_delta=fix_delta, smooth_only=smooth
            )
        except Exception as exc:
            rows.append(
                dict(
                    sigma_s=sigma_s,
                    share=share,
                    rep=rep,
                    arm=name,
                    status="REJECTED",
                    code="RUN_OPT_ERROR",
                    note=str(exc)[:160],
                    seed_spawn=list(seed[1:]),
                    wall_s=round(time.time() - t1, 3),
                )
            )
            continue
        row = dict(
            sigma_s=sigma_s,
            share=share,
            rep=rep,
            arm=name,
            status=fit["status"],
            code=fit["code"],
            seed_spawn=list(seed[1:]),
        )
        if fit["status"] == "OK":
            try:
                nat = fit["selected"]["natural"]
                p_hat = Parameters(nat["omega"], nat["beta"], nat["gamma"], nat["delta"])
                fitted = gas_path(
                    returns,
                    p_hat,
                    "student_t",
                    nat.get("shape"),
                    Settings(adam=adam, smooth_only=smooth),
                    initial_f=nat["f_init"],
                    initial_m=0.0,
                    initial_v=0.0,
                    elapsed=0,
                )
                h_hat = fitted[:, 2]
                row.update(
                    point=nat,
                    qlike_oracle=float(np.mean(np.log(h_hat) + h_true / h_hat)),
                    qlike_proxy=float(np.mean(np.log(h_hat) + r2 / h_hat)),
                    mse_h=float(np.mean((h_hat - h_true) ** 2)),
                )
            except Exception as exc:
                row.update(status="REJECTED", code="RUN_PATH_ERROR", note=str(exc)[:160])
        row["wall_s"] = round(time.time() - t1, 3)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--reps", type=int, default=REPS)
    args = ap.parse_args()
    path_out = os.path.join(OUT, "detail.jsonl")
    done = set()
    if os.path.exists(path_out):
        for line in open(path_out, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            done.add((r["sigma_s"], r["share"], r["rep"], r["arm"]))
    tasks = [
        (s, l, r)
        for s in SIGMAS
        for l in LEVERS
        for r in range(args.reps)
        if (s, l, r, "原始") not in done
    ]
    print(f"tasks={len(tasks)}", flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool, open(path_out, "a", encoding="utf-8") as fh:
        for i, rows in enumerate(pool.imap_unordered(one, tasks), 1):
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 50 == 0:
                print(f"{i}/{len(tasks)} elapsed {time.time()-t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
