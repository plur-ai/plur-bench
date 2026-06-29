#!/usr/bin/env python3
"""Offline smoke test for plur agent-bench — run: python3 tests/test_harness.py

Validates MECHANICS with the MockRunner: scenarios load, the with-memory arm
sees the seeded engrams while baseline does not, memory-dependent scenarios are
won by memory, and the cold control is a tie. No claude / PLUR / API key. The
real win-rate is a separate run with PlurClaudeRunner on a configured box.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from lib.scenario import load_all_scenarios
from lib.runner import MockRunner
from lib.harness import run_scenario

failures = 0


def check(name, cond, detail=""):
    global failures
    ok = bool(cond)
    if not ok:
        failures += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail and not ok else ""))


SCEN = os.path.join(ROOT, "scenarios")
scenarios = load_all_scenarios(SCEN)
runner = MockRunner()

print("scenario loading:")
check("loads >=7 scenarios", len(scenarios) >= 7, f"got {len(scenarios)}")
cats = {s.category for s in scenarios}
check("covers multiple categories", len(cats) >= 4, str(cats))

print("MockRunner separates memory from baseline:")
deploy = next(s for s in scenarios if s.name == "deploy-command")
mem = runner.run(deploy.prompt, True, deploy.seed_engrams)
base = runner.run(deploy.prompt, False, deploy.seed_engrams)
check("memory arm surfaces the gold", "make release" in mem.output)
check("baseline arm lacks the gold", "make release" not in base.output)

print("run_scenario (deterministic-only):")
r = run_scenario(deploy, runner, bench_root=ROOT, deterministic_only=True)
check("deploy memory score = 1.0", r.memory_score == 1.0, str(r.memory_score))
check("deploy baseline score = 0.0", r.baseline_score == 0.0, str(r.baseline_score))
check("deploy winner = memory", r.winner == "memory")

print("memory-dependent scenarios are all won by memory:")
mem_dep = [s for s in scenarios if s.category != "cold"]
results = [run_scenario(s, runner, bench_root=ROOT, deterministic_only=True) for s in mem_dep]
wins = sum(1 for x in results if x.winner == "memory")
check("every memory-dependent scenario won by memory", wins == len(mem_dep),
      f"{wins}/{len(mem_dep)}")

print("cold control behaves as a no-advantage tie:")
cold = next(s for s in scenarios if s.category == "cold")
rc = run_scenario(cold, runner, bench_root=ROOT, deterministic_only=True)
check("cold control is a tie", rc.winner == "tie", rc.winner)

print()
if failures:
    print(f"FAILED: {failures} check(s)")
    sys.exit(1)
print("ALL TESTS PASSED")
