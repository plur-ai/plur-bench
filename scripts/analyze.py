#!/usr/bin/env python3
"""
Aggregate benchmark results into comparison tables.

Reads results/*/[hash]-[ts].json files produced by the harness and groups
by (embedder, reranker, intent, scoring) for side-by-side comparison.

Usage:
    python scripts/analyze.py results
"""
import sys
import json
import os
from pathlib import Path
from collections import defaultdict


def collect(results_dir: Path) -> list[dict]:
    rows = []
    for run_dir in sorted(results_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        json_files = list(run_dir.glob("*.json"))
        if not json_files:
            continue
        # Most recent JSON per run dir wins.
        json_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        try:
            data = json.load(open(json_files[0]))
        except (OSError, json.JSONDecodeError) as e:
            print(f"[warn] could not read {json_files[0]}: {e}", file=sys.stderr)
            continue

        # The harness output stores summary fields at the top level.
        per_cat = data.get("per_category", {})
        hit10 = (
            sum(v["hit10"] for v in per_cat.values()) / len(per_cat) if per_cat else None
        )

        rows.append({
            "label": run_dir.name,
            "embedder": data.get("embedder"),
            "reranker": data.get("rerank") or data.get("reranker"),
            "search_mode": data.get("search_mode"),
            "scenarios": data.get("scenario_count"),
            "R@5": data.get("r5"),
            "R@1": data.get("r1"),
            "Hit@10": hit10,
            "Accuracy": data.get("accuracy"),
            "p50ms": data.get("latency_p50_ms"),
            "p95ms": data.get("latency_p95_ms"),
            "p99ms": data.get("latency_p99_ms"),
        })
    return rows


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def main():
    if len(sys.argv) < 2:
        print("Usage: analyze.py <results-dir>", file=sys.stderr)
        sys.exit(1)
    results_dir = Path(sys.argv[1])
    if not results_dir.is_dir():
        print(f"Not a directory: {results_dir}", file=sys.stderr)
        sys.exit(1)

    rows = collect(results_dir)
    if not rows:
        print("No results found.")
        return

    # Sort: BM25-only ablations first, then by embedder × reranker
    cols = ["label", "embedder", "reranker", "scenarios", "R@5", "R@1", "Hit@10", "Accuracy", "p50ms"]
    widths = {c: max(len(c), max((len(fmt(r.get(c))) for r in rows), default=0)) for c in cols}

    sep = "  "
    header = sep.join(c.ljust(widths[c]) for c in cols)
    print(header)
    print(sep.join("-" * widths[c] for c in cols))
    for r in rows:
        print(sep.join(fmt(r.get(c)).ljust(widths[c]) for c in cols))

    # Comparison vs published numbers.
    print()
    print("Reference baselines:")
    print("  plur.ai/benchmark.html : 86.7% accuracy, 93% Hit@10  (n=30 sample, Opus LLM-judge)")
    print("  gbrain published       : 97.6% R@5                   (n=500 real, canonical-doc scoring)")
    print("  gbrain BM25-only       : 19.8% R@5                   (n=500 real, canonical-doc scoring)")


if __name__ == "__main__":
    main()
