"""Offline verification of the configuration sets and saved aggregate scores."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
REF = BASE / "benchmarks"
CONFIG = BASE / "config"
KEY = ["partner", "year", "family"]
MODELS = ["gas", "gas_adam_relax", "gas_adam_downside_relax"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def config_checks():
    annual = pd.read_csv(CONFIG / "annual.csv")
    require(
        len(annual) == 576 and not annual.duplicated(["market", "year", "model"]).any(),
        "annual keys",
    )
    require(
        (annual.market.nunique(), annual.year.nunique(), annual.model.nunique()) == (12, 8, 6),
        "annual dimensions",
    )
    for v in annual.params:
        require(np.isfinite(json.loads(v)).all(), "nonfinite annual parameters")
    for mode, n, shared, margins in [("local", 1920, 515, 88), ("usd", 1011, 337, 110)]:
        frame = pd.read_csv(CONFIG / f"{mode}_copulas.csv")
        m = pd.read_csv(CONFIG / f"{mode}_margins.csv")
        require(len(frame) == n and not frame.duplicated(KEY + ["model"]).any(), mode + " keys")
        require(
            len(m) == margins and not m.duplicated(["market", "year", "side"]).any(),
            mode + " margins",
        )
        require(set(frame.model) == set(MODELS), mode + " model names")
        if mode == "local":
            frame = frame[frame.status == "SCORED"]
            require(
                frame.groupby("model").size().reindex(MODELS).tolist() == [517, 639, 637],
                "accepted counts",
            )
        for v in [*frame.parameters, *m.parameters]:
            require(np.isfinite(json.loads(v)).all(), "invalid estimates")
        sizes = frame.groupby(KEY).size()
        require((sizes == 3).sum() == shared, mode + " common configurations")
        print(mode, shared, "common configurations")
    return frame[KEY + ["model"]]


def usd_scores(frame, expected):
    ids = KEY + ["model"]
    require(
        set(frame.n) == {65536} and set(frame.alpha) == {0.01, 0.05},
        "wrong draw count or tail levels",
    )
    require(set(frame.seed) == {20260808, 20260809, 20260810}, "wrong seed set")
    require(
        len(frame) == 6066 and not frame.duplicated(ids + ["seed", "alpha"]).any(),
        "missing or duplicate scores",
    )
    require(len(frame.merge(expected, on=ids, validate="m:1")) == 6066, "unexpected USD key")
    require(np.isfinite(frame.FZ0).all() and (frame.observations > 0).all(), "invalid USD scores")
    require((frame.groupby(KEY).observations.nunique() == 1).all(), "inconsistent samples")
    means = frame.groupby(ids + ["alpha"]).FZ0.mean()
    result = means.groupby(["alpha", "model"]).mean().unstack().loc[[0.05, 0.01], MODELS]
    np.testing.assert_allclose(
        result.to_numpy(),
        [
            [0.9157702699824322, 0.9154477315716067, 0.915274239647251],
            [1.3970531214661992, 1.3957645173124729, 1.3942430566357908],
        ],
        rtol=0,
        atol=1e-8,
    )
    return result


def check_files(actual, ref, keys):
    def indexed(path):
        return pd.read_csv(path).set_index(keys).sort_index()

    pd.testing.assert_frame_equal(indexed(actual), indexed(ref), atol=1e-8, rtol=1e-8)
    print(actual.name, "matches", ref.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for mode in ["annual", "local", "usd"]:
        ap.add_argument("--" + mode, type=Path)
    args = ap.parse_args()
    expected = config_checks()
    if args.annual:
        check_files(args.annual / "summary.csv", REF / "annual.csv", ["model"])
    if args.local:
        check_files(args.local / "by_family.csv", REF / "local.csv", ["family", "model"])
    src = args.usd / "cells.csv" if args.usd else REF / "usd.csv"
    print("Portfolio FZ0 from", src.name)
    print(usd_scores(pd.read_csv(src), expected))
