# -*- coding: utf-8 -*-
"""前两节矩超参数：按验证样本选，再在评价期比较。

每条模拟路径按 60/20/20 分成训练、验证、评价三段。每个候选超参数组合只在训练
段估计参数，顺推过验证段与评价段。验证段用当日收益平方口径的 QLIKE 选优，与
实证部分一致；评价段同时报告真实条件方差口径与收益平方口径。

两套生成过程：
    形状：自由度时变，sigma_nu=0.3，强杠杆
    尺度：乘性尺度过程，sigma_s=0.15，强杠杆
"""
import argparse
import json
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
OUT = os.path.join(ROOT, "beta_grid")
os.makedirs(OUT, exist_ok=True)

ENTROPY = 20261020
BURN = 500
N_OBS = 1500
N_TRAIN, N_VAL = 900, 300
REPS = 150
BETA1S = [0.8, 0.9, 0.95]
BETA2S = [0.9, 0.95, 0.99, 0.999]
SHARE = 0.7

DGPS = [("shape", 0.3), ("scale", 0.15)]


def one(args):
    from simulation import core
    from simulation import estimation
    from simulation import shape_sim
    from simulation import scale_grid
    from simulation.core import Parameters, Settings, path as gas_path

    dgp, rep = args
    level = dict(DGPS)[dgp]
    seed = (ENTROPY, 22, 0 if dgp == "shape" else 1, rep)
    if dgp == "shape":
        r_all, h_all, _ = shape_sim.path(N_OBS + BURN, SHARE, level, seed)
    else:
        r_all, h_all = scale_grid.path(N_OBS + BURN, SHARE, level, seed)
    returns = r_all[BURN:]
    h_true = h_all[BURN:]
    r2 = returns**2
    train = returns[:N_TRAIN]

    jobs = []
    for fix_delta, suffix in ((True, ""), (False, "+下行")):
        jobs.append(("原始" + suffix, False, False, 0.9, 0.9, fix_delta))
        jobs += [("平滑" + suffix, False, True, b1, 0.9, fix_delta) for b1 in BETA1S]
        jobs += [
            ("归一化" + suffix, True, False, b1, b2, fix_delta) for b1 in BETA1S for b2 in BETA2S
        ]

    rows = []
    for name, adam, smooth, b1, b2, fix_delta in jobs:
        t1 = time.time()
        try:
            fit = estimation.fit(
                train,
                "student_t",
                kappa=0.0,
                adam=adam,
                fix_delta=fix_delta,
                smooth_only=smooth,
                diagnostics=False,
                beta1=b1,
                beta2=b2,
            )
        except Exception as exc:
            rows.append(
                dict(
                    dgp=dgp,
                    level=level,
                    rep=rep,
                    arm=name,
                    beta1=b1,
                    beta2=b2,
                    status="REJECTED",
                    code="RUN_OPT_ERROR",
                    note=str(exc)[:160],
                )
            )
            continue
        row = dict(
            dgp=dgp,
            level=level,
            rep=rep,
            arm=name,
            beta1=b1,
            beta2=b2,
            status=fit["status"],
            code=fit["code"],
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
                    Settings(beta1=b1, beta2=b2, adam=adam, smooth_only=smooth),
                    initial_f=nat["f_init"],
                    initial_m=0.0,
                    initial_v=0.0,
                    elapsed=0,
                )
                h_hat = fitted[:, 2]
                sl_v = slice(N_TRAIN, N_TRAIN + N_VAL)
                sl_t = slice(N_TRAIN + N_VAL, N_OBS)
                row.update(
                    point=nat,
                    nll=fit["selected"]["final_mean_nll"],
                    val_qlike=float(np.mean(np.log(h_hat[sl_v]) + r2[sl_v] / h_hat[sl_v])),
                    test_qlike=float(np.mean(np.log(h_hat[sl_t]) + r2[sl_t] / h_hat[sl_t])),
                    test_qlike_oracle=float(
                        np.mean(np.log(h_hat[sl_t]) + h_true[sl_t] / h_hat[sl_t])
                    ),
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
    path_out = os.path.join(OUT, "detail_v2.jsonl")
    done = set()
    if os.path.exists(path_out):
        for line in open(path_out, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            done.add((r["dgp"], r["rep"]))
    tasks = [(d, rep) for d, _ in DGPS for rep in range(args.reps) if (d, rep) not in done]
    print(f"tasks={len(tasks)}", flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool, open(path_out, "a", encoding="utf-8") as fh:
        for i, rows in enumerate(pool.imap_unordered(one, tasks, chunksize=1), 1):
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 20 == 0:
                print(f"{i}/{len(tasks)} elapsed {time.time()-t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
