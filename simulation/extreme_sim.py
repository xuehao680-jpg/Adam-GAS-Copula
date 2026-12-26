"""极端冲击情形模拟。

数据生成过程在 t(8) 新息上叠加稀疏跳跃，跳跃频率与幅度按第六章真实数据的
标准化残差尾部标定：
    |z|>4 占 0.39%，>5 占 0.13%，>8 占 0.03%，最大 10.49。
取每千日约 4 次跳跃，跳跃幅度在 6 到 10 之间均匀分布，符号等概率，整体缩放
回单位方差。四个模型在同一批路径上估计，重点比较冲击日与平常日的拟合误差。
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
OUT = os.path.join(ROOT, "extreme_sim")
os.makedirs(OUT, exist_ok=True)

ENTROPY = 20261020
BURN = 500
N_OBS = 1500
REPS = 300
TRAIN_FRAC = 0.7
P_JUMP = 0.004
JUMP_LO, JUMP_HI = 6.0, 10.0
NU = 8.0
TRUE = dict(omega=-0.06, beta=0.97, gamma=0.12, delta=0.08)

MODELS = [
    ("GAS", False, True),
    ("GAS+下行", False, False),
    ("对称GAS-Adam", True, True),
    ("非对称GAS-Adam", True, False),
]

# E[z^2] = (1-p)*1 + p*E[J^2]，用于缩放回单位方差
E_J2 = (JUMP_LO**2 + JUMP_LO * JUMP_HI + JUMP_HI**2) / 3.0
E_Z2 = (1 - P_JUMP) + P_JUMP * E_J2
SCALE = 1.0 / math.sqrt(E_Z2)


def innovations(n, seed):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    base = rng.standard_t(NU, size=n) * math.sqrt((NU - 2) / NU)
    jump = rng.random(n) < P_JUMP
    size = JUMP_LO + (JUMP_HI - JUMP_LO) * rng.random(n)
    sign = 2 * rng.integers(0, 2, size=n) - 1
    z = np.where(jump, sign * size, base)
    return z * SCALE, jump


def one(rep):
    from simulation import core
    from simulation import estimation
    from simulation.core import Parameters, Settings, path

    params = Parameters(**TRUE)
    seed = (ENTROPY, 6, 1, 8, N_OBS, 0, rep)
    z, jump = innovations(N_OBS + BURN, seed)
    # 预热：只推进状态，丢弃前 BURN 期
    warm = path(z[:BURN], params, "student_t", NU, Settings(kappa=0.0, adam=True), generate=True)
    f_burn = float(warm[-1, 11])
    zk, jumps_keep = z[BURN:], jump[BURN:]
    path_true = path(
        zk,
        params,
        "student_t",
        NU,
        Settings(kappa=0.0, adam=True),
        generate=True,
        initial_f=f_burn,
        initial_m=0.0,
        initial_v=0.0,
        elapsed=0,
    )
    returns = path_true[:, 0]
    h_true = path_true[:, 2]
    r2 = returns**2
    n_train = int(N_OBS * TRAIN_FRAC)
    tr, te = returns[:n_train], returns[n_train:]
    r2_te = te**2

    rows = []
    for name, adam, fix_delta in MODELS:
        t1 = time.time()
        fit = estimation.fit(returns, "student_t", kappa=0.0, adam=adam, fix_delta=fix_delta)
        row = dict(
            rep=rep,
            model=name,
            status=fit["status"],
            code=fit["code"],
            true=dict(TRUE),
            n_jump=int(jumps_keep.sum()),
            seed_spawn=list(seed[1:]),
        )
        if fit["status"] == "OK":
            nat = fit["selected"]["natural"]
            p_hat = Parameters(nat["omega"], nat["beta"], nat["gamma"], nat["delta"])
            fitted = path(
                returns,
                p_hat,
                "student_t",
                nat.get("shape"),
                Settings(adam=adam),
                initial_f=nat["f_init"],
                initial_m=0.0,
                initial_v=0.0,
                elapsed=0,
            )
            h_hat = fitted[:, 2]
            err = np.abs(h_hat - h_true)
            rel = np.abs(h_hat / h_true - 1.0)
            post = np.zeros(len(returns), dtype=bool)
            for j in np.flatnonzero(jumps_keep):
                post[j + 1 : j + 6] = True
            row.update(
                point=nat,
                nll=fit["selected"]["final_mean_nll"],
                qlike=float(np.mean(np.log(h_hat) + r2 / h_hat)),
                mse_h=float(np.mean((h_hat - h_true) ** 2)),
                mae_h=float(np.mean(err)),
                mae_jump=float(err[jumps_keep].mean()) if jumps_keep.any() else None,
                mae_calm=float(err[~jumps_keep].mean()) if (~jumps_keep).any() else None,
                rel_post=float(rel[post].mean()) if post.any() else None,
                rel_other=float(rel[~post].mean()) if (~post).any() else None,
                se=fit.get("standard_error"),
                se_code=fit.get("se_code"),
            )
            fit_tr = estimation.fit(tr, "student_t", kappa=0.0, adam=adam, fix_delta=fix_delta)
            if fit_tr["status"] == "OK":
                ntr = fit_tr["selected"]["natural"]
                p_tr = Parameters(ntr["omega"], ntr["beta"], ntr["gamma"], ntr["delta"])
                ptr = path(
                    tr,
                    p_tr,
                    "student_t",
                    ntr.get("shape"),
                    Settings(adam=adam),
                    initial_f=ntr["f_init"],
                    initial_m=0.0,
                    initial_v=0.0,
                    elapsed=0,
                )
                fwd = path(
                    te,
                    p_tr,
                    "student_t",
                    ntr.get("shape"),
                    Settings(adam=adam),
                    initial_f=float(ptr[-1, 11]),
                    initial_m=float(ptr[-1, 7]),
                    initial_v=float(ptr[-1, 8]),
                    elapsed=len(tr),
                )
                row.update(qlike_oos=float(np.mean(np.log(fwd[:, 2]) + r2_te / fwd[:, 2])))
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
            done.add((r["rep"], r["model"]))
    tasks = [r for r in range(args.reps) if (r, "GAS") not in done]
    print(f"tasks={len(tasks)}", flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool, open(path_out, "a", encoding="utf-8") as fh:
        for i, rows in enumerate(pool.imap_unordered(one, tasks), 1):
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 25 == 0:
                print(f"{i}/{len(tasks)} elapsed {time.time()-t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
