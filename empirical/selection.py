"""Shared Sobol sequence and anchor candidates for the Adam specifications."""

import math
import json
from scipy.stats import qmc
from .annual import ADAMS, PROFILES

WINDOWS = (500, 750, 1000, 1500, 2500, 3000, 0)
SEED = 20261013


def ident(c):
    return (
        c["distribution"],
        float(c["shape"]),
        int(c["window"]),
        float(c.get("beta1", 0)),
        float(c.get("beta2", 0)),
        float(c.get("clip_grad", 10)),
        c.get("static_profile", "historical_control"),
    )


def make_candidates(power, previous=None):
    seq = qmc.Sobol(d=5, scramble=True, seed=SEED).random_base2(power)
    hyper = []
    for i, u in enumerate(seq):
        dist = ("normal", "t", "ged")[i % 3]
        shape = (
            0.0
            if dist == "normal"
            else (
                2.0 + math.exp(math.log(0.01) + u[3] * math.log(998 / 0.01))
                if dist == "t"
                else 0.6 * math.exp(u[3] * math.log(20 / 0.6))
            )
        )
        b1 = (1.0 - 1e-6) * float(u[0]) if i % 2 else -math.expm1(float(u[0]) * math.log(1e-6))
        fraction = float(u[1]) if i % 2 else -math.expm1(float(u[1]) * math.log(1e-7))
        b2 = b1 + ((1.0 - 1e-7) - b1) * fraction
        hyper.append(
            dict(
                distribution=dist,
                shape=shape,
                beta1=b1,
                beta2=b2,
                clip_grad=0.001 * math.exp(float(u[2]) * math.log(1e7)),
                window=WINDOWS[min(int(u[4] * len(WINDOWS)), len(WINDOWS) - 1)],
                origin="common_Sobol",
                retained=False,
            )
        )
    pairs = [
        (0.0, 0.0),
        (0.0, 0.5),
        (0.0, 0.9),
        (0.5, 0.5),
        (0.5, 0.9),
        (0.9, 0.9),
        (0.9, 0.99),
        (0.9, 0.999),
        (0.95, 0.999),
        (0.99, 0.9999),
        (0.995, 0.99999),
        (0.999, 0.99999),
        (0.9999, 0.999999),
        (0.99999, 0.9999999),
        (0.999999, 0.9999999),
    ]
    shapes = [
        ("normal", 0.0),
        ("t", 2.01),
        ("t", 4.0),
        ("t", 8.0),
        ("t", 30.0),
        ("t", 1000.0),
        ("ged", 0.6),
        ("ged", 1.0),
        ("ged", 1.5),
        ("ged", 2.0),
        ("ged", 5.0),
        ("ged", 20.0),
    ]
    for dist, shape in shapes:
        for b1, b2 in pairs:
            for clip in (0.001, 10.0, 10000.0):
                for window in WINDOWS:
                    hyper.append(
                        dict(
                            distribution=dist,
                            shape=shape,
                            beta1=b1,
                            beta2=b2,
                            clip_grad=clip,
                            window=window,
                            origin="common_anchor",
                            retained=False,
                        )
                    )
    excluded = []
    for file in [] if previous is None else sorted((previous / "confirm").glob("*/choices.json")):
        if not any(file.parent.name.endswith("__" + m) for m in ADAMS):
            continue
        for row in json.loads(file.read_text(encoding="utf-8")):
            c = row["candidate"]
            if c["beta2"] < c["beta1"]:
                excluded.append(
                    dict(
                        task=file.parent.name,
                        objective=row["objective"],
                        beta1=c["beta1"],
                        beta2=c["beta2"],
                        reason="Outside common beta2>=beta1 rule",
                    )
                )
                continue
            for window in WINDOWS:
                hyper.append(
                    dict(
                        {k: c[k] for k in ("distribution", "shape", "beta1", "beta2", "clip_grad")},
                        window=window,
                        origin="retained_hyperparameters_only",
                        retained=True,
                    )
                )
    unique = {}
    for c in hyper:
        for profile in PROFILES:
            item = dict(c, static_profile=profile)
            key = ident(item)
            if key not in unique:
                unique[key] = item
            elif item["retained"]:
                unique[key]["retained"] = True
    values = [
        dict(
            c,
            candidate_id=i,
            moment_ratio_bound_infinity=(
                1.0
                if c["beta2"] == 0.0
                else (1.0 - c["beta1"])
                * math.sqrt(c["beta2"] / ((1.0 - c["beta2"]) * (c["beta2"] - c["beta1"] ** 2)))
            ),
        )
        for i, c in enumerate(unique.values())
    ]
    assert all(0 <= c["beta1"] < 1 and c["beta1"] <= c["beta2"] < 1 for c in values)
    return values, excluded
