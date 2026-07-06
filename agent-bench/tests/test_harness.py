#!/usr/bin/env python3
"""Offline smoke test for plur agent-bench — run: python3 tests/test_harness.py

Validates MECHANICS with the MockRunner: scenarios load, the memory arm sees the
seeded engrams while baseline does not, memory-dependent scenarios are won by
memory, the cold control is a tie, token accounting is populated, and the
full-context arm costs more tokens than memory at matched answer quality (the
token-economics mechanic, #42). No claude / PLUR / API key. The real numbers are
a separate run with PlurClaudeRunner on a configured box.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from lib.scenario import load_all_scenarios
from lib.runner import MockRunner
from lib.harness import run_scenario
from lib.pricing import cost_usd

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
check("loads >=10 scenarios", len(scenarios) >= 10, f"got {len(scenarios)}")
cats = {s.category for s in scenarios}
check("covers multiple categories", len(cats) >= 4, str(cats))
check("some scenarios carry a full_context_source",
      sum(1 for s in scenarios if s.full_context_source) >= 3,
      str(sum(1 for s in scenarios if s.full_context_source)))

print("MockRunner separates memory from baseline:")
deploy = next(s for s in scenarios if s.name == "deploy-command")
mem = runner.run(deploy.prompt, "memory", deploy.seed_engrams)
base = runner.run(deploy.prompt, "baseline", deploy.seed_engrams)
check("memory arm surfaces the gold", "make release" in mem.output)
check("baseline arm lacks the gold", "make release" not in base.output)

print("token accounting is populated:")
check("memory usage has input tokens", mem.usage.get("input_tokens", 0) > 0, str(mem.usage))
check("memory usage has output tokens", mem.usage.get("output_tokens", 0) > 0, str(mem.usage))
check("cost computed for a known model", (cost_usd(mem.usage, "claude-sonnet-4-6") or 0) > 0)
check("unknown model returns None cost (never silent $0)",
      cost_usd(mem.usage, "some-unpriced-model") is None)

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

print("token economics — full-context arm costs more than memory at matched quality:")
fc_scen = next(s for s in scenarios if s.full_context_source)
rf = run_scenario(fc_scen, runner, bench_root=ROOT, deterministic_only=True,
                  include_full_context=True)
check("full-context arm ran", rf.full_context_usage is not None)
check("memory reduces context vs full-context", (rf.context_reduction_pct or 0) > 0,
      str(rf.context_reduction_pct))
check("the saving is at matched answer quality", rf.quality_matched is True,
      f"fc={rf.full_context_score} mem_det={rf.memory_det_score}")
check("full-context input tokens exceed memory input tokens",
      rf.full_context_usage["input_tokens"] > rf.memory_usage["input_tokens"],
      f"fc={rf.full_context_usage['input_tokens']} mem={rf.memory_usage['input_tokens']}")

print()
if failures:
    print(f"FAILED: {failures} check(s)")
    sys.exit(1)
print("ALL TESTS PASSED")
