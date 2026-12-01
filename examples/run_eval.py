"""End-to-end offline demo: run two versions, summarize, compare, test significance, gate.

    python examples/run_eval.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from evalkit.dataset import load_cases  # noqa: E402
from evalkit.runner import compare_runs, gate, load, run, save, summarize  # noqa: E402
from evalkit.stats import bootstrap_ci, mcnemar_exact, paired_bootstrap  # noqa: E402
from scorers import SCORERS  # noqa: E402
from systems import bot_v1, bot_v2  # noqa: E402


def main() -> int:
    cases = load_cases(HERE / "support_cases.jsonl")
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, system in [("v1", bot_v1), ("v2", bot_v2)]:
            res = run(system, cases, SCORERS)
            save(res, Path(tmp) / f"{name}.jsonl")
            results[name] = load(Path(tmp) / f"{name}.jsonl")

    for name, res in results.items():
        s = summarize(res)
        m, lo, hi = bootstrap_ci([float(r.passed) for r in res])
        print(f"{name}: pass rate {s['pass_rate']:.2f} (95% CI {lo:.2f}-{hi:.2f}), "
              f"mean correctness {s['mean_correctness']:.2f}")
        print("     by tag:", ", ".join(f"{t}={v:.2f}" for t, v in s["pass_rate_by_tag"].items()))

    cmp = compare_runs(results["v1"], results["v2"])
    print(f"\nregressions (passed in v1, fail in v2): {cmp['regressions']}")
    print(f"fixes (failed in v1, pass in v2):        {cmp['fixes']}")

    a = [float(r.passed) for r in results["v1"]]
    b = [float(r.passed) for r in results["v2"]]
    pb = paired_bootstrap(a, b)
    mc = mcnemar_exact([bool(x) for x in a], [bool(x) for x in b])
    print(f"\npaired difference v2 - v1: {pb['mean_diff']:+.2f} (95% CI {pb['low']:+.2f} to {pb['high']:+.2f})")
    print(f"McNemar exact test: {mc['b01']} fixed, {mc['b10']} broken, p = {mc['p_value']:.3f}")

    ok, reason = gate(cmp, max_regressions=0)
    print(f"\nrelease gate: {'PASS' if ok else 'FAIL'} ({reason})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
