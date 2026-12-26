"""大样本补充：检验非对称系数偏差是否随样本量收敛。

只跑正确规格（kappa=0，真值 delta=0.08），两档样本量 6000 与 12000，
三种误差项分布各重复 300 次，比较估计均值、重复间标准差与真值的关系。
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
if not __package__:
    sys.path.insert(0, os.path.dirname(HERE))
ROOT = os.environ.get(
    "GAS_SIM_OUTPUT", os.path.join(os.path.dirname(HERE), "outputs", "simulation")
)
OUT = os.path.join(ROOT, "longT_sim")
os.makedirs(OUT, exist_ok=True)

ENTROPY = 20261020
BURN = 500
REPS = 300
TS = [6000, 12000]
DISTS = ["normal", "student_t8", "ged"]
SHAPES = {"normal": None, "student_t8": 8.0, "ged": 1.5}
TRUE = dict(omega=-0.06, beta=0.97, gamma=0.12, delta=0.08)


def one(args):
    dist, T, rep = args
    from simulation import core
    from simulation import estimation
    from simulation.core import Parameters, Settings

    family = "student_t" if dist.startswith("student") else dist
    seed = (ENTROPY, 14, DISTS.index(dist), int(T), rep)
    t0 = time.time()
    returns, f0, meta = core.simulate(
        T, Parameters(**TRUE), family, SHAPES[dist], seed, Settings(kappa=0.0), burn=BURN
    )
    fit = estimation.fit(returns, family, kappa=0.0, adam=True, fix_delta=False, diagnostics=False)
    row = dict(
        dist=dist,
        T=T,
        rep=rep,
        status=fit["status"],
        code=fit["code"],
        seed_spawn=list(seed[1:]),
        true=dict(TRUE),
        wall_s=round(time.time() - t0, 2),
    )
    if fit["status"] == "OK":
        row["point"] = fit["selected"]["natural"]
        row["nll"] = fit["selected"]["final_mean_nll"]
    return row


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
            done.add((r["dist"], r["T"], r["rep"]))
    tasks = [
        (d, T, r) for T in TS for d in DISTS for r in range(args.reps) if (d, T, r) not in done
    ]
    print(f"tasks={len(tasks)}", flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool, open(path_out, "a", encoding="utf-8") as fh:
        for i, row in enumerate(pool.imap_unordered(one, tasks), 1):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 50 == 0:
                print(f"{i}/{len(tasks)} elapsed {time.time()-t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
