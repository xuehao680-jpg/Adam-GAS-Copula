"""Development diagnostics for pre-observation marginal PIT paths."""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2, kstest

from . import protocol


def _ljung_box(values: np.ndarray, lag: int) -> dict[str, float | int]:
    centered = np.asarray(values, dtype=float) - float(np.mean(values))
    n = len(centered)
    if n <= lag + 1 or float(centered @ centered) <= 0.0:
        raise ValueError("insufficient nonconstant observations for Ljung-Box")
    denominator = float(centered @ centered)
    correlations = np.array(
        [float(centered[k:] @ centered[:-k]) / denominator for k in range(1, lag + 1)]
    )
    q = float(n * (n + 2.0) * np.sum(correlations**2 / (n - np.arange(1, lag + 1))))
    return {"Lag": lag, "Q": q, "P_Value": float(chi2.sf(q, lag))}


def diagnose_pit(pit, standardized_residual) -> dict[str, object]:
    pit = np.asarray(pit, dtype=float)
    residual = np.asarray(standardized_residual, dtype=float)
    if (
        pit.ndim != 1
        or residual.shape != pit.shape
        or len(pit) < 25
        or np.any(~np.isfinite(pit))
        or np.any(~np.isfinite(residual))
        or np.any((pit <= 0.0) | (pit >= 1.0))
    ):
        raise ValueError("invalid PIT diagnostic paths")
    ks = kstest(pit, "uniform")
    lags = tuple(lag for lag in (10, 20) if lag < len(pit) - 1)
    return {
        "Rows": len(pit),
        "PIT_Mean": float(np.mean(pit)),
        "PIT_Variance": float(np.var(pit)),
        "KS_Statistic": float(ks.statistic),
        "KS_P_Value": float(ks.pvalue),
        "PIT_Ljung_Box": [_ljung_box(pit, lag) for lag in lags],
        "Squared_Residual_Ljung_Box": [_ljung_box(residual**2, lag) for lag in lags],
        "Standardized_Residual_Mean": float(np.mean(residual)),
        "Standardized_Residual_Variance": float(np.var(residual)),
        "PIT_Boundary_Clips": int(
            np.count_nonzero((pit <= protocol.PIT_EPSILON) | (pit >= 1.0 - protocol.PIT_EPSILON))
        ),
        "Lower_01_Rate": float(np.mean(pit <= 0.01)),
        "Lower_05_Rate": float(np.mean(pit <= 0.05)),
        "Upper_95_Rate": float(np.mean(pit >= 0.95)),
        "Upper_99_Rate": float(np.mean(pit >= 0.99)),
    }
