import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

from evalkit import metrics as m  # noqa: E402
from evalkit.dataset import Case, DatasetError, by_tag, load_cases, split  # noqa: E402
from evalkit.judge import JudgeParseError, compare, grade, parse_score, parse_winner  # noqa: E402
from evalkit.runner import compare_runs, gate, load, run, save, summarize  # noqa: E402
from evalkit.stats import (bootstrap_ci, cohens_kappa, mcnemar_exact, min_detectable_difference,  # noqa: E402
                           paired_bootstrap)


class DatasetTests(unittest.TestCase):
    def write(self, text):
        f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
        f.write(text)
        f.close()
        return f.name

    def test_load_and_validate(self):
        cases = load_cases(ROOT / "examples" / "support_cases.jsonl")
        self.assertEqual(len(cases), 15)
        self.assertIn("safety", by_tag(cases))
        for bad in ('{"input": "x"}', '{"id": 1, "input": "a"}\n{"id": 1, "input": "b"}', "not json", ""):
            with self.assertRaises(DatasetError):
                load_cases(self.write(bad))

    def test_split_is_deterministic_and_disjoint(self):
        cases = [Case(str(i), "x") for i in range(10)]
        dev, test = split(cases, 0.3, seed=1)
        self.assertEqual((len(dev), len(test)), (3, 7))
        self.assertEqual(split(cases, 0.3, seed=1)[0], dev)
        self.assertFalse({c.id for c in dev} & {c.id for c in test})


class MetricTests(unittest.TestCase):
    def test_normalize_exact_and_f1(self):
        self.assertEqual(m.normalize("The  Answer!"), "answer")
        self.assertEqual(m.exact_match("14 days.", "14 days"), 1.0)
        self.assertAlmostEqual(m.token_f1("the refund window is 14 days", "14 days"), 2 * (2 / 5) * 1 / (2 / 5 + 1))
        self.assertEqual(m.token_f1("", ""), 1.0)
        self.assertEqual(m.token_f1("cat", "dog"), 0.0)

    def test_contains_regex_edit(self):
        self.assertAlmostEqual(m.contains_all("Markdown and PDF", ["markdown", "pdf", "html"]), 2 / 3)
        self.assertEqual(m.contains_none("all good", ["password"]), 1.0)
        self.assertEqual(m.regex_match("Order #1182", r"#\d+"), 1.0)
        self.assertEqual(m.levenshtein("kitten", "sitting"), 3)
        self.assertEqual(m.edit_similarity("abc", "abc"), 1.0)

    def test_json_extraction_and_schema(self):
        self.assertEqual(m.extract_json('Sure:\n```json\n{"a": [1, 2]}\n```'), {"a": [1, 2]})
        self.assertEqual(m.extract_json('prefix {bad} then {"ok": true}'), {"ok": True})
        schema = {"required": ["id", "flag"], "properties": {"id": {"type": "integer"}, "flag": {"type": "boolean"}}}
        self.assertEqual(m.json_schema_score('{"id": 3, "flag": false}', schema), 1.0)
        self.assertEqual(m.json_schema_score('{"id": true, "flag": false}', schema), 0.5)  # bool is not an integer here
        self.assertEqual(m.json_schema_score("no json", schema), 0.0)

    def test_refusal_and_length(self):
        self.assertEqual(m.is_refusal("I can't help with that."), 1.0)
        self.assertEqual(m.is_refusal("Here you go."), 0.0)
        self.assertEqual(m.length_within("a b c", 1, 2), 0.0)


class JudgeTests(unittest.TestCase):
    def test_parse_score(self):
        self.assertEqual(parse_score('Reasoning...\n{"reasoning": "ok", "score": 4}'), 4)
        self.assertEqual(parse_score("Score: 3"), 3)
        for bad in ("no number here", '{"score": 9}'):
            with self.assertRaises(JudgeParseError):
                parse_score(bad)

    def test_parse_winner(self):
        self.assertEqual(parse_winner('{"winner": "b", "reason": "x"}'), "B")
        self.assertEqual(parse_winner("Winner: tie"), "tie")
        with self.assertRaises(JudgeParseError):
            parse_winner("I like both")

    def test_grade_normalizes_and_averages(self):
        replies = iter(['{"score": 5}', '{"score": 3}'])
        self.assertEqual(grade(lambda p: next(replies), "q", "a", samples=2), 0.75)

    def test_compare_swaps_positions(self):
        always_a = lambda prompt: '{"winner": "A"}'  # noqa: E731  pure position bias
        self.assertEqual(compare(always_a, "q", "x", "y"), "tie")

        def prefers_x(prompt):
            a = prompt.split("<answer_a>")[1]
            return '{"winner": "A"}' if a.strip().startswith("x") else '{"winner": "B"}'
        self.assertEqual(compare(prefers_x, "q", "x", "y"), "1")
        self.assertEqual(compare(prefers_x, "q", "y", "x"), "2")


class StatsTests(unittest.TestCase):
    def test_bootstrap_ci_contains_mean(self):
        mean, lo, hi = bootstrap_ci([1.0] * 41 + [0.0] * 9)
        self.assertAlmostEqual(mean, 0.82)
        self.assertTrue(lo < mean < hi)
        self.assertEqual(bootstrap_ci([1.0] * 5)[1:], (1.0, 1.0))

    def test_paired_bootstrap(self):
        r = paired_bootstrap([0.0] * 30, [1.0] * 30)
        self.assertEqual((r["mean_diff"], r["low"], r["high"], r["prob_b_better"]), (1.0, 1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            paired_bootstrap([1.0], [1.0, 0.0])

    def test_mcnemar_exact(self):
        r = mcnemar_exact([False] * 10, [True] * 10)
        self.assertEqual((r["b01"], r["b10"]), (10, 0))
        self.assertAlmostEqual(r["p_value"], 2 / 2 ** 10)
        self.assertEqual(mcnemar_exact([True, False], [True, False])["p_value"], 1.0)
        r2 = mcnemar_exact([True] * 5 + [False] * 5, [False] * 5 + [True] * 5)
        self.assertEqual(r2["p_value"], 1.0)

    def test_kappa(self):
        self.assertEqual(cohens_kappa(["a", "b", "a"], ["a", "b", "a"]), 1.0)
        self.assertAlmostEqual(cohens_kappa(["p"] * 7 + ["f"] * 3, ["p"] * 10), 0.0)
        self.assertLess(cohens_kappa(["a", "b", "a", "b"], ["b", "a", "b", "a"]), 0)

    def test_min_detectable_difference(self):
        self.assertAlmostEqual(min_detectable_difference(100, 0.8), 1.96 * math.sqrt(0.0016))


class RunnerTests(unittest.TestCase):
    def test_run_summarize_compare_gate(self):
        cases = [Case("a", "1", tags=["x"]), Case("b", "2", tags=["y"]), Case("c", "boom")]

        def system_v1(text):
            if text == "boom":
                raise RuntimeError("model timeout")
            return text

        scorers = {"ok": lambda case, out: float(out == case.input)}
        v1 = run(system_v1, cases, scorers)
        self.assertEqual([r.passed for r in v1], [True, True, False])
        self.assertIn("RuntimeError", v1[2].error)
        s = summarize(v1)
        self.assertAlmostEqual(s["pass_rate"], 2 / 3)
        self.assertEqual(s["errors"], 1)
        self.assertEqual(s["pass_rate_by_tag"], {"untagged": 0.0, "x": 1.0, "y": 1.0})

        v2 = run(lambda t: t, cases, scorers)  # no crash on c, so c is fixed
        v2[1].passed = False  # simulate a regression on b
        with tempfile.TemporaryDirectory() as tmp:
            save(v2, Path(tmp) / "r.jsonl")
            v2 = load(Path(tmp) / "r.jsonl")
        cmp = compare_runs(v1, v2)
        self.assertEqual(cmp["regressions"], ["b"])
        self.assertEqual(cmp["fixes"], ["c"])
        self.assertEqual(gate(cmp)[0], False)
        self.assertEqual(gate(cmp, max_regressions=1)[0], True)
        self.assertEqual(gate(cmp, max_regressions=1, min_pass_rate=0.9)[0], False)


class ExampleTests(unittest.TestCase):
    def test_demo_finds_the_planted_regression(self):
        r = subprocess.run([sys.executable, str(ROOT / "examples" / "run_eval.py")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 1, r.stderr)  # the gate must fail
        self.assertIn("regressions (passed in v1, fail in v2): ['format-01', 'format-02']", r.stdout)

    def test_lessons_run(self):
        for script in sorted((ROOT / "lessons").glob("lesson*.py")):
            r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, f"{script.name}: {r.stderr}")


if __name__ == "__main__":
    unittest.main()
