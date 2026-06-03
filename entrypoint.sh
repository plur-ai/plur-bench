#!/usr/bin/env bash
# plur-bench entrypoint — parses config/matrix.yaml and runs each combination.
#
# Modes:
#   matrix   (default) — run every entry in config/matrix.yaml
#   single   — run one config via env vars (for debugging)
#   shell    — drop into bash inside the container
#
# Mounted volumes:
#   /app/corpus   — LongMemEval-S YAML
#   /app/results  — per-run output directories

set -euo pipefail

MODE="${1:-matrix}"

cd /app

# Ensure corpus is present (or fetch).
if [ ! -f corpus/longmemeval-s.yaml ]; then
  echo "[entrypoint] corpus missing; fetching..."
  ./scripts/fetch-corpus.sh
fi

case "$MODE" in
  matrix)
    echo "[entrypoint] running matrix from config/matrix.yaml"
    npx tsx scripts/run-matrix.ts \
      --matrix config/matrix.yaml \
      --corpus corpus/longmemeval-s.yaml \
      --results-dir results
    echo "[entrypoint] matrix complete. Summary:"
    python3 scripts/analyze.py results
    ;;
  single)
    : "${EMBEDDER:?need EMBEDDER}"
    : "${RERANKER:?need RERANKER (or 'off')}"
    : "${INTENT:?need INTENT (on|off)}"
    : "${SCORING:?need SCORING (deterministic|canonical_doc|llm_judge)}"
    echo "[entrypoint] single run: embedder=$EMBEDDER reranker=$RERANKER intent=$INTENT scoring=$SCORING"
    npx tsx benchmark/run.ts \
      --corpus corpus/longmemeval-s.yaml \
      --embedder "$EMBEDDER" \
      --rerank "$(if [ "$RERANKER" = "off" ]; then echo off; else echo on; fi)" \
      --output "results/single-$(date +%Y%m%dT%H%M%S)"
    ;;
  shell)
    exec bash
    ;;
  *)
    echo "Unknown mode: $MODE"
    echo "Use: matrix | single | shell"
    exit 1
    ;;
esac
