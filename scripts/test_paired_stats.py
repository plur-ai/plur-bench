#!/usr/bin/env python3
"""
Tests for paired_stats.py — run: python3 scripts/test_paired_stats.py

Known-answer cases. Pure stdlib, no pytest dependency (the repo is TS; Python is
only the analysis layer). Asserts with tolerances; prints PASS/FAIL per case.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from paired_stats import (
    mcnemar_exact,
    wilson_ci,
    tost_equivalence,
    contingency,
    paired_compare,
)

EPS = 1e-6
failures = 0


def check(name, cond, detail=""):
    global failures
    status = "PASS" if cond else "FAIL"
    if not cond:
        failures += 1
    print(f"  [{status}] {name}" + (f"  — {detail}" if detail and not cond else ""))


def approx(a, b, tol=1e-4):
    return abs(a - b) <= tol


# ─── McNemar exact (two-sided binomial on discordant pairs) ──────────────
print("McNemar exact:")
# b=10, c=0 → n=10, p = 2 * C(10,0) * 0.5^10 = 2/1024
check("b=10,c=0", approx(mcnemar_exact(10, 0), 2 * 0.5 ** 10), f"got {mcnemar_exact(10,0)}")
# perfectly symmetric → p capped at 1.0
check("b=3,c=3 → 1.0", approx(mcnemar_exact(3, 3), 1.0), f"got {mcnemar_exact(3,3)}")
# b=8,c=1 → n=9, 2*(C(9,0)+C(9,1))*0.5^9 = 2*10/512
check("b=8,c=1", approx(mcnemar_exact(8, 1), 2 * 10 / 512), f"got {mcnemar_exact(8,1)}")
# no discordant pairs → identical → p=1.0
check("b=0,c=0 → 1.0", approx(mcnemar_exact(0, 0), 1.0), f"got {mcnemar_exact(0,0)}")
# symmetric in its args
check("symmetry", approx(mcnemar_exact(2, 7), mcnemar_exact(7, 2)))
# the realistic rerank case b=3,c=6 → not significant
check("b=3,c=6 not sig", mcnemar_exact(3, 6) > 0.05, f"got {mcnemar_exact(3,6)}")

# ─── Wilson 95% score interval ───────────────────────────────────────────
print("Wilson 95% CI:")
lo, hi = wilson_ci(97, 100)
check("0.97@100 lower≈0.915", approx(lo, 0.9155, tol=2e-3), f"lo={lo}")
check("0.97@100 upper≈0.990", approx(hi, 0.9897, tol=2e-3), f"hi={hi}")
check("CI contains phat", lo < 0.97 < hi)
lo2, hi2 = wilson_ci(50, 100)
check("0.5@100 symmetric-ish", approx((lo2 + hi2) / 2, 0.5, tol=0.02))
check("0/0 → [0,1] guard", wilson_ci(0, 0) == (0.0, 1.0))

# ─── TOST equivalence on paired difference ───────────────────────────────
print("TOST equivalence (paired):")
# rerank-like: N=500, A_only=3, B_only=6, delta=2pp → 90% CI within ±0.02
res = tost_equivalence(n_a_only=3, n_b_only=6, n=500, delta=0.02)
check("rerank≈hybrid equivalent", res["equivalent"] is True, str(res))
check("diff = +0.006", approx(res["diff"], 0.006), str(res))
check("90%CI inside ±delta", res["ci_low"] > -0.02 and res["ci_high"] < 0.02, str(res))
# a big difference is NOT equivalent within 2pp
res2 = tost_equivalence(n_a_only=2, n_b_only=80, n=500, delta=0.02)
check("big gap not equivalent", res2["equivalent"] is False, str(res2))

# ─── contingency + paired_compare integration ────────────────────────────
print("contingency / paired_compare:")
arm_a = {"q1": True, "q2": True, "q3": False, "q4": True, "q5": False}
arm_b = {"q1": True, "q2": False, "q3": True, "q4": True, "q5": True}
c = contingency(arm_a, arm_b)
# both: q1,q4 → 2; a_only: q2 → 1; b_only: q3,q5 → 2; neither: 0
check("n_both=2", c["n_both"] == 2, str(c))
check("n_a_only=1", c["n_a_only"] == 1, str(c))
check("n_b_only=2", c["n_b_only"] == 2, str(c))
check("n_neither=0", c["n_neither"] == 0, str(c))
check("paired N=5", c["n"] == 5, str(c))

cmp = paired_compare(arm_a, arm_b, delta=0.10)
check("recall_a=0.6", approx(cmp["recall_a"], 0.6))
check("recall_b=0.8", approx(cmp["recall_b"], 0.8))
check("has mcnemar_p", "mcnemar_p" in cmp)
check("has wilson_a/b", "wilson_a" in cmp and "wilson_b" in cmp)

print()
if failures:
    print(f"FAILED: {failures} check(s)")
    sys.exit(1)
print("ALL TESTS PASSED")
