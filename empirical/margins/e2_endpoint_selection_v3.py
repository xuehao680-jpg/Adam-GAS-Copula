"""Deterministic machine-precision endpoint selection for E2 v3.

The equivalence class is anchored once at the strict global minimum.  It is
therefore not widened by pairwise comparisons between adjacent endpoints.
Only the final tie break uses ``start_id``.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterable
from typing import TypeVar


RecordT = TypeVar("RecordT")

NLL_TIE_MULTIPLIER = 8


def canonical_float_hex(value: float) -> str:
    """Return the unique Python hexadecimal spelling of one finite float."""

    if isinstance(value, bool):
        raise TypeError("boolean is not a canonical floating-point value")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("value is not convertible to float") from exc
    if not math.isfinite(number):
        raise ValueError("canonical floating-point value must be finite")
    return number.hex()


def parse_canonical_float_hex(encoded: str) -> float:
    """Parse a finite float and reject noncanonical hexadecimal spellings."""

    if not isinstance(encoded, str):
        raise TypeError("canonical hexadecimal value must be a string")
    try:
        number = float.fromhex(encoded)
    except ValueError as exc:
        raise ValueError("invalid hexadecimal floating-point value") from exc
    if not math.isfinite(number):
        raise ValueError("canonical floating-point value must be finite")
    if number.hex() != encoded:
        raise ValueError("noncanonical hexadecimal floating-point spelling")
    return number


def nll_tie_tolerance(strict_min: float) -> float:
    """Compute the frozen tolerance from the strict global NLL minimum."""

    if isinstance(strict_min, bool):
        raise TypeError("strict minimum must be a floating-point value")
    minimum = float(strict_min)
    if not math.isfinite(minimum):
        raise ValueError("strict minimum must be finite")
    scale = max(1.0, abs(minimum))
    return NLL_TIE_MULTIPLIER * sys.float_info.epsilon * scale


def select_best_endpoint(
    valid_records: Iterable[RecordT],
    nll_getter: Callable[[RecordT], float] = lambda item: item["replay_nll"],
    start_id_getter: Callable[[RecordT], int] = lambda item: item["start_id"],
) -> RecordT | None:
    """Select one endpoint using the frozen global-minimum equivalence class.

    ``valid_records`` is expected to have passed the upstream numerical gates.
    The caller supplies only endpoints that already passed the numerical
    gates.  Malformed records therefore fail closed rather than being silently
    removed.  The comparison uses the frozen difference formula directly;
    computing ``strict_min + tolerance`` first can round at a different binary
    boundary.
    """

    finite_records: list[tuple[RecordT, float, int]] = []
    seen_start_ids: set[int] = set()
    for record in valid_records:
        try:
            raw_nll = nll_getter(record)
            raw_start_id = start_id_getter(record)
        except (TypeError, ValueError, OverflowError, KeyError) as exc:
            raise ValueError("valid endpoint record is malformed") from exc
        if isinstance(raw_nll, bool) or isinstance(raw_start_id, bool):
            raise ValueError("valid endpoint record contains a boolean scalar")
        try:
            nll = float(raw_nll)
            start_id = int(raw_start_id)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("valid endpoint record is malformed") from exc
        if not math.isfinite(nll):
            raise ValueError("valid endpoint NLL must be finite")
        if raw_start_id != start_id or start_id not in {0, 1, 2}:
            raise ValueError("valid endpoint start_id must be one of 0, 1, 2")
        if start_id in seen_start_ids:
            raise ValueError("valid endpoint start_id values must be unique")
        seen_start_ids.add(start_id)
        finite_records.append((record, nll, start_id))

    if not finite_records:
        return None

    strict_min = min(nll for _, nll, _ in finite_records)
    tolerance = nll_tie_tolerance(strict_min)
    equivalent = [item for item in finite_records if 0.0 <= item[1] - strict_min <= tolerance]
    return min(equivalent, key=lambda item: item[2])[0]


__all__ = [
    "NLL_TIE_MULTIPLIER",
    "canonical_float_hex",
    "nll_tie_tolerance",
    "parse_canonical_float_hex",
    "select_best_endpoint",
]
