"""Summarize completed repetitions, keeping model-specific and paired samples separate."""

import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd


def param_stats(d, keys):
    data = d.copy()
    for name in ("omega", "beta", "gamma", "delta"):
        data[name] = data.point.map(lambda v: v[name])
    if "model" in data:
        data.loc[data.model.isin(["GAS", "对称GAS-Adam"]), "delta"] = np.nan
    cols = ["omega", "beta", "gamma", "delta"]
    group = data.groupby(keys)
    return pd.concat(
        [
            group.size().rename("valid"),
            group[cols].mean(),
            group[cols].std(ddof=0).add_suffix("_sd"),
        ],
        axis=1,
    )


def paired_grid(d):
    arms = ["原始", "原始+下行", "平滑", "平滑+下行", "归一化", "归一化+下行"]
    d = d.dropna(subset=["val_qlike", "test_qlike", "test_qlike_oracle"])
    best = d.loc[d.groupby(["dgp", "rep", "arm"]).val_qlike.idxmin()]
    rows = []
    for (dgp, metric), table in (
        ((k, m), g.pivot(index="rep", columns="arm", values=m))
        for k, g in best.groupby("dgp")
        for m in ["test_qlike_oracle", "test_qlike"]
    ):
        table = table.reindex(columns=arms).dropna()
        if table.empty:
            continue
        for arm in arms:
            row = dict(dgp=dgp, metric=metric, arm=arm, common=len(table), mean=table[arm].mean())
            for label, ref in [
                ("gas", "原始"),
                ("matched", "原始+下行" if arm.endswith("+下行") else "原始"),
            ]:
                delta = table[arm] - table[ref]
                row["difference_" + label] = delta.mean()
                row["halfwidth_" + label] = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(root, out):
    out.mkdir(exist_ok=True, parents=True)

    def save(table, name):
        print(name, len(table))
        table.to_csv(out / (name + ".csv"), index=False)

    def load(part):
        src = root / part
        if not src.exists():
            return pd.DataFrame()
        with src.open(encoding="utf-8-sig") as f:
            d = pd.DataFrame(json.loads(line) for line in f if line.strip())
        if d.empty:
            return d
        print(part, len(d), "records,", sum(d.status == "OK"), "successful")
        return d[d.status == "OK"].copy()

    baseline = load("thesis_sim3/detail.jsonl")
    if not baseline.empty:
        keys = ["dist", "model"]
        save(param_stats(baseline, keys).reset_index(), "estimates")
        fields = [
            "nll",
            "aic",
            "mse_h",
            "mae_h",
            "qlike_h",
            "qlike",
            "qlike_oos",
            "mse_oos",
            "mae_oos",
        ]
        group = baseline.groupby(keys)
        cols = [c for c in fields if c in baseline]
        save(
            pd.concat(
                [group[cols].mean(), group[cols].count().add_suffix("_n")], axis=1
            ).reset_index(),
            "baseline",
        )
    long = load("longT_sim/detail.jsonl")
    if not long.empty:
        if not baseline.empty:
            long = pd.concat(
                [long, baseline[baseline.model == "非对称GAS-Adam"].assign(T=1500)],
                ignore_index=True,
            )
        save(param_stats(long, ["dist", "T"]).reset_index(), "sample_size")
    jump = load("extreme_sim/detail.jsonl")
    if not jump.empty:
        g = jump.groupby("model")
        save(
            g[["rel_post", "rel_other", "mse_h", "qlike_oos"]]
            .mean()
            .assign(valid=g.size(), oos_valid=g.qlike_oos.count())
            .reset_index(),
            "shock",
        )
        wide = (
            jump.pivot(index="rep", columns="model", values="rel_post")
            .reindex(columns=["GAS", "GAS+下行", "对称GAS-Adam", "非对称GAS-Adam"])
            .dropna()
        )
        if not wide.empty:
            save(
                pd.DataFrame(
                    [
                        dict(
                            common=len(wide),
                            reference=a,
                            model=b,
                            reduction_pp=100 * (wide[a] - wide[b]).mean(),
                        )
                        for a, b in [("GAS", "GAS+下行"), ("GAS+下行", "非对称GAS-Adam")]
                    ]
                ),
                "shock_paired",
            )
    d = load("beta_grid/detail_v2.jsonl")
    if not d.empty:
        save(paired_grid(d), "alternative_dgp")
    persistent = load("jump_persist/detail_b95.jsonl")
    if not persistent.empty:
        g = persistent[persistent.kappa.eq(1.0)].groupby("arm")
        save(
            g[["rel_post", "rel_other", "qlike_oracle", "qlike_proxy"]]
            .mean()
            .assign(valid=g.size())
            .reset_index(),
            "persistent",
        )
    if all(x.empty for x in (baseline, long, jump, d, persistent)):
        raise ValueError("No successful repetitions found")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--root",
        type=Path,
        default=Path(
            os.environ.get(
                "GAS_SIM_OUTPUT", Path(__file__).resolve().parents[1] / "outputs/simulation"
            )
        ),
    )
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    summarize(args.root, args.out or args.root / "tables")
