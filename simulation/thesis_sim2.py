"""基准模拟：2×2 模型结构、双口径评价、样本外预测。

模型结构（对应论文的两项机制）
    标准 GAS          无归一化，无下行项
    GAS + 下行        无归一化，有下行项
    对称 GAS-Adam     有归一化，无下行项
    非对称 GAS-Adam   有归一化，有下行项

评价口径
    主口径 r²（收益平方代理）
    附件口径 真实条件方差 h（模拟才可得）

样本外预测
    前 70% 估计参数，后 30% 一阶向前预测，QLIKE 用 r² 口径。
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
OUT = os.path.join(ROOT, "thesis_sim3")
os.makedirs(OUT, exist_ok=True)

ENTROPY = 20261020
BURN = 500
N_OBS = 1500
REPS = 300
TRAIN_FRAC = 0.7

DISTS = ["normal", "student_t8", "ged"]
SHAPES = {"normal": None, "student_t8": 8.0, "ged": 1.5}
TRUE = dict(omega=-0.06, beta=0.97, gamma=0.12, delta=0.08)

MODELS = [
    ("GAS", False, True),
    ("GAS+下行", False, False),
    ("对称GAS-Adam", True, True),
    ("非对称GAS-Adam", True, False),
]


def canonical(d):
    return "student_t" if d.startswith("student_t") else d


def qlike(h, r2):
    return float(np.mean(np.log(h) + r2 / h))


def filtered(params, family, shape, adam, values, init):
    from simulation import core

    return core.path(
        values,
        params,
        family,
        shape,
        core.Settings(adam=adam),
        initial_f=init["f"],
        initial_m=init["m"],
        initial_v=init["v"],
        elapsed=init["elapsed"],
    )


def one(args):
    dist, rep = args
    from simulation import core
    from simulation import estimation
    from simulation.core import Parameters, Settings, path

    family = canonical(dist)
    shape = SHAPES[dist]
    params = Parameters(**TRUE)
    seed = (ENTROPY, 5, DISTS.index(dist), 8, N_OBS, 0, rep)
    returns, f0, meta = core.simulate(
        N_OBS, params, family, shape, seed, Settings(kappa=0.0, adam=True), burn=BURN
    )
    truth = path(
        returns,
        params,
        family,
        shape,
        Settings(kappa=0.0, adam=True),
        initial_f=f0,
        initial_m=0.0,
        initial_v=0.0,
        elapsed=0,
    )
    h_true = truth[:, 2]
    r2 = returns**2

    n_train = int(N_OBS * TRAIN_FRAC)
    tr, te = returns[:n_train], returns[n_train:]
    r2_te = te**2

    rows = []
    for name, adam, fix_delta in MODELS:
        t1 = time.time()
        fit = estimation.fit(returns, family, kappa=0.0, adam=adam, fix_delta=fix_delta)
        row = dict(
            dist=dist,
            family=family,
            n=N_OBS,
            rep=rep,
            model=name,
            seed_spawn=list(seed[1:]),
            status=fit["status"],
            code=fit["code"],
            true=dict(TRUE),
        )
        if fit["status"] == "OK":
            nat = fit["selected"]["natural"]
            p_hat = Parameters(nat["omega"], nat["beta"], nat["gamma"], nat["delta"])
            fitted = path(
                returns,
                p_hat,
                family,
                nat.get("shape"),
                Settings(adam=adam),
                initial_f=nat["f_init"],
                initial_m=0.0,
                initial_v=0.0,
                elapsed=0,
            )
            h_hat = fitted[:, 2]
            k_params = len(estimation.names(family, fix_delta))
            nll = fit["selected"]["final_mean_nll"]
            row.update(
                point=nat,
                nll=nll,
                loglik=-nll * N_OBS,
                aic=2 * k_params + 2 * N_OBS * nll,
                mse_h=float(np.mean((h_hat - h_true) ** 2)),
                mae_h=float(np.mean(np.abs(h_hat - h_true))),
                qlike_h=qlike(h_hat, h_true),
                qlike=float(np.mean(np.log(h_hat) + r2 / h_hat)),
                mse_r2=float(np.mean((h_hat - r2) ** 2)),
                mae_r2=float(np.mean(np.abs(h_hat - r2))),
                se=fit.get("standard_error"),
                se_code=fit.get("se_code"),
            )

            # 样本外：前 70% 估参，后 30% 一阶向前预测
            fit_tr = estimation.fit(tr, family, kappa=0.0, adam=adam, fix_delta=fix_delta)
            if fit_tr["status"] == "OK":
                nat_tr = fit_tr["selected"]["natural"]
                p_tr = Parameters(nat_tr["omega"], nat_tr["beta"], nat_tr["gamma"], nat_tr["delta"])
                ptr = path(
                    tr,
                    p_tr,
                    family,
                    nat_tr.get("shape"),
                    Settings(adam=adam),
                    initial_f=nat_tr["f_init"],
                    initial_m=0.0,
                    initial_v=0.0,
                    elapsed=0,
                )
                fwd = path(
                    te,
                    p_tr,
                    family,
                    nat_tr.get("shape"),
                    Settings(adam=adam),
                    initial_f=float(ptr[-1, 11]),
                    initial_m=float(ptr[-1, 7]),
                    initial_v=float(ptr[-1, 8]),
                    elapsed=len(tr),
                )
                h_te = fwd[:, 2]
                row.update(
                    qlike_oos=qlike(h_te, r2_te),
                    mse_oos=float(np.mean((h_te - r2_te) ** 2)),
                    mae_oos=float(np.mean(np.abs(h_te - r2_te))),
                    oos_status="OK",
                )
            else:
                row.update(oos_status="REJECTED", oos_code=fit_tr["code"])
        row["wall_s"] = round(time.time() - t1, 3)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--reps", type=int, default=REPS)
    args = ap.parse_args()
    tasks = [(d, r) for d in DISTS for r in range(args.reps)]
    path_out = os.path.join(OUT, "detail.jsonl")
    done = set()
    if os.path.exists(path_out):
        for line in open(path_out, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            done.add((r["dist"], r["rep"], r["model"]))
    tasks = [t for t in tasks if (t[0], t[1], "GAS") not in done]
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
