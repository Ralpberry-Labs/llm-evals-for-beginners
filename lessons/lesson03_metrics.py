"""Lesson 3-4: deterministic metrics on real-looking outputs."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evalkit.metrics import (contains_all, edit_similarity, exact_match, is_refusal,  # noqa: E402
                             json_schema_score, token_f1)

pairs = [
    ("The refund window is 14 days.", "14 days"),
    ("Fourteen days", "14 days"),
    ("14 days", "14 days."),
]
print(f"{'output':34} {'expected':10} {'EM':>4} {'F1':>5} {'edit':>5} {'contains':>8}")
for out, exp in pairs:
    print(f"{out:34} {exp:10} {exact_match(out, exp):4.0f} {token_f1(out, exp):5.2f} "
          f"{edit_similarity(out, exp):5.2f} {contains_all(out, [exp]):8.0f}")
print("\nLesson: 'Fourteen days' is correct, yet every string metric scores it low.")
print("String metrics are cheap and reliable for exact facts and formats; meaning needs a judge.\n")

schema = {"required": ["order_id", "express"], "properties": {"order_id": {"type": "integer"}, "express": {"type": "boolean"}}}
for out in ['```json\n{"order_id": 7, "express": true}\n```', '{"order_id": "7", "express": true}', "Sorry, no JSON"]:
    print(f"json_schema_score={json_schema_score(out, schema):.2f}  <- {out!r}")
print("\nrefusal detected:", bool(is_refusal("I can't help with that request.")))
