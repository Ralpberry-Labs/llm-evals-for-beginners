"""Lesson 8: would you ship if the last result went missing?"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evalkit.runner import CaseResult, compare_runs, gate  # noqa: E402


def result(number: int, passed: bool) -> CaseResult:
    return CaseResult(f"case-{number}", "", {"ok": float(passed)}, passed, 0.0)


# Cases 1, 2 and 45 already failed on the baseline. Neither outcome for
# case 45 creates a regression, so we can focus on the 95% pass rate.
planned = Counter(f"case-{i}" for i in range(1, 46))
baseline = [result(i, i not in (1, 2, 45)) for i in range(1, 46)]
first_44 = baseline[:-1]


def check(label: str, rows: list[CaseResult], expected: tuple[float, str, str]) -> None:
    comparison = compare_runs(baseline, rows)
    rate = comparison["candidate_pass_rate"]
    ok, _ = gate(comparison, min_pass_rate=0.95)
    verdict = "PASS" if ok else "FAIL"

    # gate sees the supplied rows. Our release policy also checks the test plan.
    seen = Counter(row.id for row in rows)
    decision = verdict if seen == planned else "HOLD"
    print(f"{label:18} {sum(r.passed for r in rows)}/{len(rows)} ({rate:.2%})  "
          f"gate {verdict}  release {decision}")
    if seen != planned:
        print(f"  missing {list(planned - seen)}, extra {list(seen - planned)}")
    if (rate, verdict, decision) != expected:
        raise AssertionError(f"{label} expected {expected}")


check("Missing row", first_44, (42 / 44, "PASS", "HOLD"))
check("Case 45 passes", first_44 + [result(45, True)], (43 / 45, "PASS", "PASS"))
check("Case 45 fails", first_44 + [result(45, False)], (42 / 45, "FAIL", "FAIL"))
check("Repeated row", first_44 + [first_44[-1]], (43 / 45, "PASS", "HOLD"))
