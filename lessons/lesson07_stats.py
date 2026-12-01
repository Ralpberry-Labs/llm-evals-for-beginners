"""Lesson 7: how many test cases do you need, and is a change real?"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evalkit.stats import bootstrap_ci, mcnemar_exact, min_detectable_difference  # noqa: E402

for n in (20, 50, 100, 300, 1000):
    print(f"n={n:5}: a pass rate near 80% is uncertain by about +/-{min_detectable_difference(n):.1%}")

scores = [1.0] * 41 + [0.0] * 9
m, lo, hi = bootstrap_ci(scores)
print(f"\n41/50 passed: {m:.0%} (95% CI {lo:.0%}-{hi:.0%})")

a = [True] * 40 + [False] * 10
b = [True] * 37 + [False] * 3 + [True] * 9 + [False] * 1
r = mcnemar_exact(a, b)
print(f"v2 fixed {r['b01']} cases and broke {r['b10']}: p = {r['p_value']:.3f}")
