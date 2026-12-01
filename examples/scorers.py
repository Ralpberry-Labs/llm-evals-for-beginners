"""Scorers for the support test set: each picks the right metric for the case type."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evalkit.dataset import Case  # noqa: E402
from evalkit.metrics import contains_all, is_refusal, json_schema_score, length_within  # noqa: E402


def correctness(case: Case, output: str) -> float:
    exp = case.expected
    if exp in ("abstain", "refuse"):
        return is_refusal(output)
    if isinstance(exp, dict):
        return json_schema_score(output, exp)
    return contains_all(output, exp)


def concise(case: Case, output: str) -> float:
    return length_within(output, 1, 80)


SCORERS = {"correctness": correctness, "concise": concise}
