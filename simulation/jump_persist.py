# -*- coding: utf-8 -*-
"""跳跃持久性与更新方式的边界。

生成过程：GJR-GARCH 基准 + 稀疏跳跃。

    u_t = sqrt(h_t) eps_t,        eps_t 为单位方差 t(6)
    J_t = 0 或 sign*U(6,10),      频率 0.4%，符号等概率
    r_t = u_t + J_t
    h_{t+1} = omega + (alpha + gamma 1{r_t<0}) (u_t + kappa J_t)^2 + beta h_t

kappa 控制跳跃是否进入方差递推。kappa=0 时跳跃完全短暂，冲击日之后条件方差
不受影响，对冲击的正确反应是零；kappa=1 时跳跃完全持久，进入递推的方式与
普通新息相同。真实条件方差为 h_{t+1} + V_J，V_J 为跳跃的方差，是常数。

四个候选与六种设定都不含这一结构，全部误设。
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
OUT = os.path.join(ROOT, "jump_persist")
os.makedirs(OUT, exist_ok=True)

ENTROPY = 20261020
BURN = 500
N_OBS = 1500
REPS = 300
NU = 6.0
RHO = 0.985
BETA = 0.93
LEVER = 0.7
P_JUMP = 0.004
JUMP_LO, JUMP_HI = 6.0, 10.0
KAPPAS = [1.0]  # Table 5-8. Set [0, .25, .5, .75, 1.] for the supplementary grid.

ARMS = [
    ("原始", False, True, False),
    ("原始+下行", False, False, False),
    ("平滑", False, True, True),
    ("平滑+下行", False, False, True),
    ("归一化", True, True, False),
    ("归一化+下行", True, False, False),
]


def coefficients(share=LEVER):
    target = RHO - BETA
    alpha = target / (1.0 + share / (2.0 * (1.0 - share)))
    gamma = share * alpha / (1.0 - share)
    return alpha, gamma


def path(n, kappa, seed):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    alpha, gamma = coefficients()
    e_j2 = (JUMP_LO**2 + JUMP_LO * JUMP_HI + JUMP_HI**2) / 3.0
    v_j = P_JUMP * e_j2
    omega = (1.0 - RHO) * (1.0 - v_j)

    eps = rng.standard_t(NU, size=n) * math.sqrt((NU - 2) / NU)
    jump = rng.random(n) < P_JUMP
    size = JUMP_LO + (JUMP_HI - JUMP_LO) * rng.random(n)
    sign = 2 * rng.integers(0, 2, size=n) - 1
    jm = np.where(jump, sign * size, 0.0)

    h = np.empty(n)
    u = np.empty(n)
    r = np.empty(n)
    h[0] = 1.0 - v_j
    u[0] = math.sqrt(h[0]) * eps[0]
    r[0] = u[0] + jm[0]
    for t in range(1, n):
        prev = u[t - 1] + kappa * jm[t - 1]
        lev = gamma * prev * prev if r[t - 1] < 0 else 0.0
        h[t] = omega + alpha * prev * prev + lev + BETA * h[t - 1]
        u[t] = math.sqrt(h[t]) * eps[t]
        r[t] = u[t] + jm[t]
    return r, h + v_j, jump


def one(args):
    kappa, rep, beta1 = args
    from simulation import core
    from simulation import estimation
    from simulation.core import Parameters, Settings, path as gas_path

    seed = (ENTROPY, 19, int(round(kappa * 100)), rep)
    r_all, v_all, jump_all = path(N_OBS + BURN, kappa, seed)
    returns = r_all[BURN:]
    v_true = v_all[BURN:]
    jumps = jump_all[BURN:]
    r2 = returns**2
    post = np.zeros(len(returns), dtype=bool)
    for j in np.flatnonzero(jumps):
        post[j : min(j + 5, len(returns))] = True

    rows = []
    for name, adam, fix_delta, smooth in ARMS:
        t1 = time.time()
        try:
            fit = estimation.fit(
                returns,
                "student_t",
                kappa=0.0,
                adam=adam,
                fix_delta=fix_delta,
                smooth_only=smooth,
                beta1=beta1,
            )
        except Exception as exc:
            rows.append(
                dict(
                    kappa=kappa,
                    rep=rep,
                    arm=name,
                    status="REJECTED",
                    code="RUN_OPT_ERROR",
                    note=str(exc)[:160],
                )
            )
            continue
        row = dict(
            kappa=kappa,
            rep=rep,
            arm=name,
            status=fit["status"],
            code=fit["code"],
            n_jump=int(jumps.sum()),
            beta1=beta1,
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
                    Settings(beta1=beta1, adam=adam, smooth_only=smooth),
                    initial_f=nat["f_init"],
                    initial_m=0.0,
                    initial_v=0.0,
                    elapsed=0,
                )
                h_hat = fitted[:, 2]
                rel = np.abs(h_hat / v_true - 1.0)
                row.update(
                    point=nat,
                    qlike_oracle=float(np.mean(np.log(h_hat) + v_true / h_hat)),
                    qlike_proxy=float(np.mean(np.log(h_hat) + r2 / h_hat)),
                    rel_post=float(rel[post].mean()) if post.any() else None,
                    rel_other=float(rel[~post].mean()) if (~post).any() else None,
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
    ap.add_argument("--beta1", type=float, default=0.95)
    args = ap.parse_args()
    path_out = os.path.join(OUT, f"detail_b{int(round(args.beta1*100))}.jsonl")
    done = set()
    if os.path.exists(path_out):
        for line in open(path_out, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            done.add((r["kappa"], r["rep"], r["arm"]))
    tasks = [
        (k, rep, args.beta1)
        for k in KAPPAS
        for rep in range(args.reps)
        if (k, rep, "原始") not in done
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
