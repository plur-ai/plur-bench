#!/usr/bin/env python3
"""plur agent-bench — does PLUR memory improve agent outcomes, and save tokens?

A/B over agent tasks. Two questions:
  1. Does memory beat no-memory?  memory vs baseline arm (winner).           [H2a]
  2. Does memory reach the same answer as dumping the whole source, cheaper?
     memory vs full_context arm (context reduction). [token economics, #42]

Reframed from datacore-bench so the single variable is PLUR memory and a run is
reproducible by anyone (each scenario carries its own synthetic seed_engrams, and
an optional `full_context_source` for the token-economics arm).

Usage:
    python run.py --list
    python run.py --mock --deterministic-only                  # offline demo, no claude/PLUR
    python run.py --mock --deterministic-only --full-context   # + token economics
    python run.py --category convention                        # real run (needs claude + PLUR)
    python run.py --model claude-haiku-4-5 --full-context      # cross-tier + token economics
"""
import argparse
import json
import os
import statistics
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.scenario import load_all_scenarios
from lib.harness import run_scenario, HarnessResult
from lib.runner import PlurClaudeRunner, MockRunner
from lib.pricing import cost_usd

BENCH_ROOT = os.path.dirname(os.path.abspath(__file__))
SCENARIOS_DIR = os.path.join(BENCH_ROOT, "scenarios")
RESULTS_DIR = os.path.join(BENCH_ROOT, "results")


def list_scenarios(d: str) -> None:
    scenarios = load_all_scenarios(d)
    if not scenarios:
        print("No scenarios found.")
        return
    print(f"{'Name':<32} {'Category':<16} {'FullCtx':<8} Description")
    print("-" * 88)
    for s in scenarios:
        fc = "yes" if s.full_context_source else "-"
        print(f"{s.name:<32} {s.category:<16} {fc:<8} {s.description}")


def run_harness(d, category, runner, deterministic_only, include_full_context) -> list[HarnessResult]:
    scenarios = load_all_scenarios(d)
    if category:
        scenarios = [s for s in scenarios if s.category == category]
    if not scenarios:
        print("No matching scenarios found.")
        return []
    results = []
    for i, s in enumerate(scenarios, 1):
        print(f"[{i}/{len(scenarios)}] {s.name} ({s.category})")
        r = run_scenario(s, runner, bench_root=BENCH_ROOT,
                         deterministic_only=deterministic_only,
                         include_full_context=include_full_context)
        results.append(r)
        line = f"  -> winner: {r.winner} (memory={r.memory_score:.2f}, baseline={r.baseline_score:.2f})"
        if r.context_reduction_pct is not None:
            q = "matched" if r.quality_matched else "LOWER"
            line += f" | context -{r.context_reduction_pct*100:.0f}% vs full-context (quality {q})"
        print(line)
    return results


def _arm_report(usage: dict, model: str) -> dict:
    c = cost_usd(usage, model)
    return {"usage": usage, "cost_usd": c}


def write_report(results: list[HarnessResult], model: str) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d")
    path = os.path.join(RESULTS_DIR, f"{ts}-agent-bench.json")
    wins = sum(1 for r in results if r.winner == "memory")
    ties = sum(1 for r in results if r.winner == "tie")
    losses = sum(1 for r in results if r.winner == "baseline")
    print(f"\n{len(results)} scenarios: {wins} memory wins, {ties} ties, {losses} baseline wins")

    reductions = [r.context_reduction_pct for r in results if r.context_reduction_pct is not None]
    token_econ = None
    if reductions:
        matched = sum(1 for r in results
                      if r.context_reduction_pct is not None and r.quality_matched)
        med = statistics.median(reductions)
        token_econ = {
            "n_full_context": len(reductions),
            "median_context_reduction_pct": round(med * 100, 1),
            "n_quality_matched": matched,
            "note": ("memory vs full-context input tokens, per scenario. "
                     "Only 'quality_matched' scenarios support a saving-at-equal-quality claim."),
        }
        print(f"token economics: median context reduction "
              f"{med*100:.0f}% across {len(reductions)} scenarios "
              f"({matched} at matched quality) vs full-context injection")

    json.dump({
        "timestamp": ts, "model": model,
        "summary": {"n": len(results), "memory_wins": wins, "ties": ties, "baseline_wins": losses},
        "token_economics": token_econ,
        "results": [{
            "scenario": r.scenario_name, "category": r.category, "winner": r.winner,
            "memory_score": r.memory_score, "baseline_score": r.baseline_score,
            "memory_duration_ms": r.memory_duration_ms, "baseline_duration_ms": r.baseline_duration_ms,
            "memory": _arm_report(r.memory_usage, model),
            "baseline": _arm_report(r.baseline_usage, model),
            "full_context": (_arm_report(r.full_context_usage, model)
                             if r.full_context_usage else None),
            "context_reduction_pct": (round(r.context_reduction_pct * 100, 1)
                                      if r.context_reduction_pct is not None else None),
            "quality_matched": r.quality_matched,
            "scores_detail": r.scores_detail,
        } for r in results],
    }, open(path, "w"), indent=2)
    return path


def main():
    ap = argparse.ArgumentParser(description="plur agent-bench — memory outcomes + token economics")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--category", type=str)
    ap.add_argument("--model", type=str, default="claude-sonnet-4-6")
    ap.add_argument("--scenarios-dir", type=str, default=SCENARIOS_DIR)
    ap.add_argument("--deterministic-only", action="store_true", help="skip LLM judge (offline, no API key)")
    ap.add_argument("--full-context", action="store_true",
                    help="also run the full-context arm and report the token/cost reduction (#42)")
    ap.add_argument("--mock", action="store_true", help="use the offline MockRunner (no claude/PLUR)")
    args = ap.parse_args()

    if args.list:
        list_scenarios(args.scenarios_dir)
        return
    runner = MockRunner() if args.mock else PlurClaudeRunner(model=args.model)
    results = run_harness(args.scenarios_dir, args.category, runner,
                          args.deterministic_only, args.full_context)
    if results:
        print(f"\nReport: {write_report(results, args.model)}")


if __name__ == "__main__":
    main()
