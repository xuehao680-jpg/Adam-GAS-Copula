"""Locations used by local reproducibility runs."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent
ROOT = R.parent
CONFIG = ROOT / "config"


class Stopped(RuntimeError):
    pass


def check_stop():
    if (ROOT / "STOP").exists():
        raise Stopped("STOP file found in the project root")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def panel(folder, market):
    f = pd.read_csv(
        Path(folder) / f"{market}.csv", usecols=["date", "returns"], float_precision="round_trip"
    )
    f["date"] = pd.to_datetime(f.date, format="%Y-%m-%d", errors="raise")
    if (
        f.empty
        or f.date.isna().any()
        or not f.date.is_monotonic_increasing
        or f.date.duplicated().any()
        or not np.isfinite(f.returns).all()
    ):
        raise ValueError(f"Check dates and returns for {market}")
    if market == "DJIA":
        f = f[f.date != "2024-12-25"]
    return f[f.date.between("2002-03-04", "2025-04-30")].reset_index(drop=True)
