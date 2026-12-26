"""Pure selection helpers for the frozen H19 remediation panel."""

from __future__ import annotations

import math

from . import margin_calibration_protocol


def scalar_gate_failures(statistics: dict[str, object]) -> tuple[str, ...]:
    failures = []
    if (
        statistics["PIT_Mean_Standardized_Deviation"]
        > margin_calibration_protocol.STANDARDIZED_DEVIATION_LIMIT
    ):
        failures.append("pit_mean")
    if (
        abs(statistics["PIT_Variance"] - margin_calibration_protocol.PIT_VARIANCE_TARGET)
        > margin_calibration_protocol.PIT_VARIANCE_ABSOLUTE_TOLERANCE
    ):
        failures.append("pit_variance")
    if any(
        value > margin_calibration_protocol.STANDARDIZED_DEVIATION_LIMIT
        for value in statistics["Tail_Standardized_Deviations"].values()
    ):
        failures.append("tail_coverage")
    if statistics["PIT_Clip_Fraction"] > margin_calibration_protocol.MAX_PIT_CLIP_FRACTION:
        failures.append("pit_clipping")
    return tuple(failures)


def select_candidate(candidates: list[dict]) -> dict | None:
    eligible = []
    for candidate in candidates:
        if candidate.get("Status") not in {"VALID", "COMPLETE"}:
            continue
        nll = candidate.get("Validation_Mean_NLL")
        diagnostics = candidate.get("Diagnostics")
        if (
            not isinstance(diagnostics, dict)
            or not isinstance(nll, (int, float))
            or not math.isfinite(float(nll))
            or scalar_gate_failures(diagnostics)
        ):
            continue
        eligible.append(candidate)
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda item: (
            float(item["Validation_Mean_NLL"]),
            str(item["Canonical_Candidate_ID"]),
        ),
    )
