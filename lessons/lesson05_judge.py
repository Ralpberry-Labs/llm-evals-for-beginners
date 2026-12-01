"""Lesson 5: LLM-as-judge.

Offline, this uses a toy keyword 'judge' so you can see the mechanics. With a real model:
    python lessons/lesson05_judge.py --llm     (Ollama by default; set JUDGE_BASE_URL, JUDGE_MODEL, JUDGE_API_KEY)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import re  # noqa: E402

from evalkit.judge import compare, grade, openai_compatible_judge  # noqa: E402


def toy_judge(prompt: str) -> str:
    """Pretends to be a judge: rewards answers that repeat the reference's key number."""
    if "Answer A:" in prompt:
        a = prompt.split("<answer_a>")[1].split("</answer_a>")[0]
        b = prompt.split("<answer_b>")[1].split("</answer_b>")[0]
        winner = "A" if len(a.split()) > len(b.split()) else "B"   # a deliberately length-biased toy
        return f'{{"winner": "{winner}", "reason": "toy"}}'
    ref = prompt.split("<reference>")[1].split("</reference>")[0]
    ans = prompt.split("<answer>")[1].split("</answer>")[0]
    nums = set(re.findall(r"\d+", ref))
    score = 5 if nums and nums <= set(re.findall(r"\d+", ans)) else 2
    return f'The answer {"matches" if score == 5 else "does not match"} the reference.\n{{"reasoning": "toy", "score": {score}}}'


judge = openai_compatible_judge() if "--llm" in sys.argv else toy_judge
q = "What is the refund window for annual plans?"
for answer in ["Annual plans can be refunded within 14 days.", "Fourteen days from purchase.", "There is no refund."]:
    print(f"grade={grade(judge, q, answer, reference='14 days'):.2f}  {answer}")

print("\nPairwise with position swap (cancels position bias; disagreements become ties):")
short = "14 days."
long = "Refunds for annual plans are available, and the exact window depends on several factors we review."
print("winner:", compare(judge, q, short, long))
print("The toy judge prefers longer answers in BOTH orders, so the long, worse answer wins: swapping")
print("fixes position bias, not length bias. Rubrics, reference answers and human spot checks are still needed.")
