"""Lesson 6: can you trust the judge? Measure agreement with human labels."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evalkit.stats import cohens_kappa  # noqa: E402

human = ["pass", "pass", "fail", "pass", "fail", "pass", "pass", "fail", "pass", "pass"]
judge = ["pass", "pass", "fail", "pass", "pass", "pass", "pass", "fail", "pass", "fail"]
agree = sum(h == j for h, j in zip(human, judge)) / len(human)
print(f"raw agreement: {agree:.0%}")
print(f"Cohen's kappa: {cohens_kappa(human, judge):.2f}  (1 = perfect, 0 = chance level)")
always_pass = ["pass"] * len(human)
print(f"a judge that always says pass: agreement {sum(h == 'pass' for h in human) / len(human):.0%}, "
      f"kappa {cohens_kappa(human, always_pass):.2f}")
print("Raw agreement looks good even for a useless judge; kappa corrects for chance.")
