# -*- coding: utf-8 -*-
"""峰度时变的数据生成过程：自由度随时间变化，条件方差严格不变。

     nu_t = exp(log nu0 + kappa_t), kappa_t = phi kappa_{t-1} + sigma_nu eta_t
     z_t  = t_{nu_t} / sqrt(nu_t/(nu_t-2))      =>  E[z_t^2] = 1,  Var(r_t|F_{t-1}) = h_t
     r_t  = sqrt(h_t) z_t
     h_t  = omega + (alpha + gamma 1{u_{t-1}<0}) u_{t-1}^2 + beta h_{t-1},  u_t = sqrt(h_t) z_t

真实条件方差就是 h_t，不含近似成分；变化的是标准化新息分布的尾部形状，
因而条件得分的尺度随时间变化，这正是 Adam 二阶矩要处理的情形。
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
OUT = os.path.join(ROOT, "shape_sim")
os.makedirs(OUT, exist_ok=True)

ENTROPY = 20261020
BURN = 500
N_OBS = 1500
REPS = 400
RHO = 0.985
BETA = 0.93
NU0 = 6.0
PHI_NU = 0.98

SIGMAS = [0.0, 0.3, 0.6, 1.0]
LEVERS = [0.0, 0.7]

ARMS = [
    ("原始", False, True, False),
    ("原始+下行", False, False, False),
    ("平滑", False, True, True),
    ("平滑+下行", False, False, True),
    ("归一化", True, True, False),
    ("归一化+下行", True, False, False),
]


def coefficients(share, beta=BETA, rho=RHO):
    target = rho - beta
    alpha = target / (1.0 + share / (2.0 * (1.0 - share)))
    gamma = share * alpha / (1.0 - share)
    return (1.0 - rho), alpha, gamma


def path(n, share, sigma_nu, seed):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    omega, alpha, gamma = coefficients(share)
    if sigma_nu > 0:
        var_nu = sigma_nu**2 / (1 - PHI_NU**2)
        kappa = np.empty(n)
        kappa[0] = math.sqrt(var_nu) * rng.standard_normal()
        eta = rng.standard_normal(n)
        for i in range(1, n):
            kappa[i] = PHI_NU * kappa[i - 1] + sigma_nu * eta[i]
        kappa = kappa - 0.5 * var_nu
    else:
        kappa = np.zeros(n)
    nu = NU0 * np.exp(kappa)
    nu = np.clip(nu, 2.2, 200.0)
    z = rng.standard_normal(n)
    g = rng.gamma(nu / 2.0, 2.0)
    eps = z / np.sqrt(g / nu) * np.sqrt((nu - 2.0) / nu)
    h = np.empty(n)
    u = np.empty(n)
    h[0] = 1.0
    u[0] = math.sqrt(h[0]) * eps[0]
    for t in range(1, n):
        prev = u[t - 1]
        h[t] = (
            omega
            + alpha * prev * prev
            + (gamma * prev * prev if prev < 0 else 0.0)
            + BETA * h[t - 1]
        )
        u[t] = math.sqrt(h[t]) * eps[t]
    return u, h, nu


def one(args):
    sigma_nu, share, rep = args
    from simulation import core
    from simulation import estimation
    from simulation.core import Parameters, Settings, path as gas_path

    seed = (ENTROPY, 17, int(round(share * 100)), int(round(sigma_nu * 100)), rep)
    r_all, h_all, nu_all = path(N_OBS + BURN, share, sigma_nu, seed)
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
                    sigma_nu=sigma_nu,
                    share=share,
                    rep=rep,
                    arm=name,
                    status="REJECTED",
                    code="RUN_OPT_ERROR",
                    note=str(exc)[:160],
                )
            )
            continue
        row = dict(
            sigma_nu=sigma_nu,
            share=share,
            rep=rep,
            arm=name,
            status=fit["status"],
            code=fit["code"],
            seed_spawn=list(seed[1:]),
            nu_mean=float(np.mean(nu_all[BURN:])),
            nu_sd=float(np.std(np.log(nu_all[BURN:]))),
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
                    shape_hat=nat.get("shape"),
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
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()
    name = "detail" + (f"_{args.tag}" if args.tag else "") + ".jsonl"
    path_out = os.path.join(OUT, name)
    done = set()
    if os.path.exists(path_out):
        for line in open(path_out, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            done.add((r["sigma_nu"], r["share"], r["rep"], r["arm"]))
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
        for i, rows in enumerate(pool.imap_unordered(one, tasks, chunksize=1), 1):
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 50 == 0:
                print(f"{i}/{len(tasks)} elapsed {time.time()-t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
