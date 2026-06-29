#!/usr/bin/env python3
"""plur agent-bench — does PLUR memory improve agent outcomes?

A/B over agent tasks: the same prompt run WITH PLUR memory vs WITHOUT, scored
deterministically (offline) and by an LLM judge that does not know which arm had
memory. Reframed from datacore-bench so the single variable is PLUR memory and a
run is reproducible by anyone (each scenario carries its own synthetic
seed_engrams).

Usage:
    python run.py --list
    python run.py --mock --deterministic-only        # offline demo, no claude/PLUR
    python run.py --category convention               # real run (needs claude + PLUR)
    python run.py --model claude-haiku-4-5            # cross-tier
"""
import argparse
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.scenario import load_all_scenarios
from lib.harness import run_scenario, HarnessResult
from lib.runner import PlurClaudeRunner, MockRunner

BENCH_ROOT = os.path.dirname(os.path.abspath(__file__))
SCENARIOS_DIR = os.path.join(BENCH_ROOT, "scenarios")
RESULTS_DIR = os.path.join(BENCH_ROOT, "results")


def list_scenarios(d: str) -> None:
    scenarios = load_all_scenarios(d)
    if not scenarios:
        print("No scenarios found.")
        return
    print(f"{'Name':<32} {'Category':<16} Description")
    print("-" * 80)
    for s in scenarios:
        print(f"{s.name:<32} {s.category:<16} {s.description}")


def run_harness(d, category, runner, deterministic_only) -> list[HarnessResult]:
    scenarios = load_all_scenarios(d)
    if category:
        scenarios = [s for s in scenarios if s.category == category]
    if not scenarios:
        print("No matching scenarios found.")
        return []
    results = []
    for i, s in enumerate(scenarios, 1):
        print(f"[{i}/{len(scenarios)}] {s.name} ({s.category})")
        r = run_scenario(s, runner, bench_root=BENCH_ROOT, deterministic_only=deterministic_only)
        results.append(r)
        print(f"  -> winner: {r.winner} (memory={r.memory_score:.2f}, baseline={r.baseline_score:.2f})")
    return results


def write_report(results: list[HarnessResult], model: str) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d")
    path = os.path.join(RESULTS_DIR, f"{ts}-agent-bench.json")
    wins = sum(1 for r in results if r.winner == "memory")
    ties = sum(1 for r in results if r.winner == "tie")
    losses = sum(1 for r in results if r.winner == "baseline")
    print(f"\n{len(results)} scenarios: {wins} memory wins, {ties} ties, {losses} baseline wins")
    json.dump({
        "timestamp": ts, "model": model,
        "summary": {"n": len(results), "memory_wins": wins, "ties": ties, "baseline_wins": losses},
        "results": [{
            "scenario": r.scenario_name, "category": r.category, "winner": r.winner,
            "memory_score": r.memory_score, "baseline_score": r.baseline_score,
            "memory_duration_ms": r.memory_duration_ms, "baseline_duration_ms": r.baseline_duration_ms,
            "scores_detail": r.scores_detail,
        } for r in results],
    }, open(path, "w"), indent=2)
    return path


def main():
    ap = argparse.ArgumentParser(description="plur agent-bench — with vs without PLUR memory")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--category", type=str)
    ap.add_argument("--model", type=str, default="claude-sonnet-4-6")
    ap.add_argument("--scenarios-dir", type=str, default=SCENARIOS_DIR)
    ap.add_argument("--deterministic-only", action="store_true", help="skip LLM judge (offline, no API key)")
    ap.add_argument("--mock", action="store_true", help="use the offline MockRunner (no claude/PLUR)")
    args = ap.parse_args()

    if args.list:
        list_scenarios(args.scenarios_dir)
        return
    runner = MockRunner() if args.mock else PlurClaudeRunner(model=args.model)
    results = run_harness(args.scenarios_dir, args.category, runner, args.deterministic_only)
    if results:
        print(f"\nReport: {write_report(results, args.model)}")


if __name__ == "__main__":
    main()
