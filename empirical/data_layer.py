"""Read-only local-return inputs, aligned by common target date.

Calibration loading stops at the first non-calibration row in each margin;
future numeric values are never converted or passed to the optimizer.
"""

from pathlib import Path
import csv
import gzip
import math
from .common import check_stop

NUMERIC = (
    "return",
    "conditional_mean",
    "forecast_variance",
    "standardized_residual",
    "pit",
    "log_density",
)
ROLES = ("calibration", "validation", "test")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def _margin(path, year, calibration_only):
    check_stop()
    import pandas as pd

    path = Path(path)
    rows, identity, previous, last_role = [], None, None, -1
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        need(
            set(("date", "role", "model", "distribution", "shape") + NUMERIC)
            <= set(reader.fieldnames),
            "Missing frozen local marginal columns",
        )
        for i, row in enumerate(reader):
            if i % 256 == 0:
                check_stop()
            date, role = row["date"], row["role"]
            expected = (
                "calibration"
                if date <= f"{year-4}-12-31"
                else "validation" if date <= f"{year-1}-12-31" else "test"
            )
            need(role == expected and role in ROLES, "Marginal role/date mismatch")
            need(previous is None or previous < date, "Repeated or unordered local target date")
            need(date <= min(f"{year}-12-31", "2025-04-30"), "Future marginal observations")
            need(ROLES.index(role) >= last_role, "Marginal role ordering differs")
            previous, last_role = date, ROLES.index(role)
            if calibration_only and role != "calibration":
                break
            current = dict(
                model=row["model"], distribution=row["distribution"], shape=float(row["shape"])
            )
            need(
                identity is None or current == identity,
                "Marginal distribution identity changed within year",
            )
            identity = current
            values = {name: float(row[name]) for name in NUMERIC}
            need(
                all(math.isfinite(value) for value in values.values()),
                "Nonfinite frozen marginal values",
            )
            need(
                values["forecast_variance"] > 0 and 0 < values["pit"] < 1,
                "Invalid marginal variance or PIT",
            )
            rows.append(dict(date=date, role=role, **values))
    need(rows and identity is not None, "Empty marginal prefix")
    return pd.DataFrame(rows), identity


def load_case(case, calibration_only=False):
    """Return (aligned local frame, metadata) without modifying any source."""
    check_stop()
    import numpy as np
    import pandas as pd

    year = int(case["year"])
    need(2018 <= year <= 2025, "Unexpected forecast year")
    a, ia = _margin(case["anchor_path"], year, calibration_only)
    b, ib = _margin(case["partner_path"], year, calibration_only)
    # Each return retains its own market's original holding interval. Only
    # target dates are joined, exactly as the frozen local-calendar design.
    joined = a.merge(b, on="date", how="inner", suffixes=("_a", "_b"), validate="one_to_one")
    need(len(joined) > 0 and joined.role_a.equals(joined.role_b), "Paired target-date roles differ")
    frame = joined[["date"]].copy()
    frame["role"] = joined.role_a
    for side in ("a", "b"):
        for target, source in (
            ("pit", "pit"),
            ("z", "standardized_residual"),
            ("mu", "conditional_mean"),
            ("h", "forecast_variance"),
            ("log_density", "log_density"),
            ("r", "return"),
        ):
            frame[target + "_" + side] = joined[source + "_" + side].to_numpy(float)
    counts = {role: int(frame.role.eq(role).sum()) for role in ROLES}
    need(
        counts["calibration"] >= 30 and counts["calibration"] == int(case["calibration_rows"]),
        "Paired calibration rows differ from frozen inventory",
    )
    need(
        frame.date.is_monotonic_increasing and not frame.date.duplicated().any(),
        "Paired calendar invalid",
    )
    if calibration_only:
        need(
            counts["validation"] == counts["test"] == 0, "Future numeric rows in calibration loader"
        )
    else:
        need(counts["validation"] >= 30 and counts["test"] > 0, "Missing validation/test rows")
        for name, field in (("validation", "nval"), ("test", "ntest")):
            expected = int(case[field])
            need(counts[name] == expected, "Frozen paired role count differs: " + name)
    need(
        np.isfinite(frame.drop(columns=["date", "role"]).to_numpy(float)).all(),
        "Invalid paired numbers",
    )
    metadata = dict(
        role_counts=counts,
        margin_identities=dict(a=ia, b=ib),
        calibration_end=frame.loc[frame.role.eq("calibration"), "date"].iloc[-1],
        data_domain="local_returns_common_target_date",
        numeric_validation_test_rows_read=(
            0 if calibration_only else counts["validation"] + counts["test"]
        ),
        source_files=[str(case["anchor_path"]), str(case["partner_path"])],
        sources_modified=False,
        hashes_computed=False,
    )
    check_stop()
    return frame.reset_index(drop=True), metadata
