"""Lesson 2: test sets as JSON Lines, with validation."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Case:
    id: str
    input: str
    expected: object = None             # reference answer, list of required facts, or JSON object
    tags: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class DatasetError(ValueError):
    pass


def load_cases(path: str | Path) -> list[Case]:
    cases, seen = [], set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"line {n}: invalid JSON ({exc.msg})") from exc
        for key in ("id", "input"):
            if key not in raw:
                raise DatasetError(f"line {n}: missing '{key}'")
        if raw["id"] in seen:
            raise DatasetError(f"line {n}: duplicate id {raw['id']!r}")
        seen.add(raw["id"])
        cases.append(Case(str(raw["id"]), raw["input"], raw.get("expected"), list(raw.get("tags", [])),
                          {k: v for k, v in raw.items() if k not in {"id", "input", "expected", "tags"}}))
    if not cases:
        raise DatasetError("dataset is empty")
    return cases


def split(cases: list[Case], dev_fraction: float = 0.3, seed: int = 0) -> tuple[list[Case], list[Case]]:
    """Deterministic dev/test split. Tune prompts on dev; report on test."""
    shuffled = cases[:]
    random.Random(seed).shuffle(shuffled)
    cut = max(1, round(len(shuffled) * dev_fraction))
    return shuffled[:cut], shuffled[cut:]


def by_tag(cases: list[Case]) -> dict[str, list[Case]]:
    groups: dict[str, list[Case]] = {}
    for c in cases:
        for t in c.tags or ["untagged"]:
            groups.setdefault(t, []).append(c)
    return groups
