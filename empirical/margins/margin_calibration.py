"""Multiplicity and calibration gates for H19 development PIT paths."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import cramervonmises, kstest

from . import margin_calibration_protocol as calibration_protocol
from .pit_diagnostics import diagnose_pit


def holm_adjust(p_values) -> dict[str, np.ndarray]:
    """Return Holm adjusted p-values and frozen-alpha rejection decisions."""

    values = np.asarray(p_values, dtype=float)
    if (
        values.ndim != 1
        or len(values) < 1
        or np.any(~np.isfinite(values))
        or np.any((values < 0.0) | (values > 1.0))
    ):
        raise ValueError("Holm p-values must be a finite vector in [0, 1]")
    order = np.argsort(values, kind="stable")
    ranked = values[order]
    adjusted_ranked = np.maximum.accumulate((len(values) - np.arange(len(values))) * ranked)
    adjusted_ranked = np.minimum(adjusted_ranked, 1.0)
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = adjusted_ranked
    return {
        "Adjusted_P_Value": adjusted,
        "Reject": adjusted < calibration_protocol.FAMILYWISE_ALPHA,
    }


def calibration_statistics(pit, standardized_residual) -> dict[str, object]:
    pit = np.asarray(pit, dtype=float)
    residual = np.asarray(standardized_residual, dtype=float)
    base = diagnose_pit(pit, residual)
    cvm = cramervonmises(pit, "uniform")
    n = len(pit)
    mean_z = abs(float(np.mean(pit)) - 0.5) / math.sqrt(1.0 / (12.0 * n))
    tail_z = {}
    for probability in (0.01, 0.05):
        observed = float(np.mean(pit <= probability))
        tail_z[f"lower_{probability:g}"] = abs(observed - probability) / math.sqrt(
            probability * (1.0 - probability) / n
        )
        observed = float(np.mean(pit >= 1.0 - probability))
        tail_z[f"upper_{1.0 - probability:g}"] = abs(observed - probability) / math.sqrt(
            probability * (1.0 - probability) / n
        )
    return {
        **base,
        "CVM_Statistic": float(cvm.statistic),
        "CVM_P_Value": float(cvm.pvalue),
        "PIT_Mean_Standardized_Deviation": float(mean_z),
        "Tail_Standardized_Deviations": tail_z,
        "PIT_Clip_Fraction": base["PIT_Boundary_Clips"] / n,
    }


def evaluate_panel_gate(market_statistics: dict[str, dict]) -> dict[str, object]:
    if len(market_statistics) != calibration_protocol.MARKET_COUNT:
        raise ValueError("calibration panel must contain all 12 frozen markets")
    uniform_labels, uniform_p = [], []
    serial_labels, serial_p = [], []
    scalar_failures = []
    for market in sorted(market_statistics):
        stats = market_statistics[market]
        uniform_labels.extend((f"{market}/KS", f"{market}/CVM"))
        uniform_p.extend((stats["KS_P_Value"], stats["CVM_P_Value"]))
        for group in ("PIT_Ljung_Box", "Squared_Residual_Ljung_Box"):
            for record in stats[group]:
                serial_labels.append(f"{market}/{group}/{record['Lag']}")
                serial_p.append(record["P_Value"])
        if (
            stats["PIT_Mean_Standardized_Deviation"]
            > calibration_protocol.STANDARDIZED_DEVIATION_LIMIT
        ):
            scalar_failures.append(f"{market}: PIT mean")
        if (
            abs(stats["PIT_Variance"] - calibration_protocol.PIT_VARIANCE_TARGET)
            > calibration_protocol.PIT_VARIANCE_ABSOLUTE_TOLERANCE
        ):
            scalar_failures.append(f"{market}: PIT variance")
        if stats["PIT_Clip_Fraction"] > calibration_protocol.MAX_PIT_CLIP_FRACTION:
            scalar_failures.append(f"{market}: PIT clipping")
        if any(
            value > calibration_protocol.STANDARDIZED_DEVIATION_LIMIT
            for value in stats["Tail_Standardized_Deviations"].values()
        ):
            scalar_failures.append(f"{market}: tail coverage")
    uniform = holm_adjust(uniform_p)
    serial = holm_adjust(serial_p)
    uniform_rejections = [
        label for label, reject in zip(uniform_labels, uniform["Reject"], strict=True) if reject
    ]
    serial_rejections = [
        label for label, reject in zip(serial_labels, serial["Reject"], strict=True) if reject
    ]
    passed = not uniform_rejections and not serial_rejections and not scalar_failures
    return {
        "Status": "PASS" if passed else "FAIL",
        "Uniformity_Holm_Rejections": uniform_rejections,
        "Serial_Holm_Rejections": serial_rejections,
        "Scalar_Gate_Failures": scalar_failures,
        "Evaluation_Access": calibration_protocol.EVALUATION_ACCESS,
    }
