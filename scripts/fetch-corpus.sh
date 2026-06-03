#!/usr/bin/env bash
# Fetch LongMemEval-S corpus from HuggingFace and convert to PLUR scenario YAML.
#
# Usage: ./scripts/fetch-corpus.sh
#
# Output: corpus/longmemeval-s.yaml (~260 MB)

set -euo pipefail

CORPUS_DIR="$(dirname "$0")/../corpus"
mkdir -p "$CORPUS_DIR"

if [ -f "$CORPUS_DIR/longmemeval-s.yaml" ]; then
  echo "[fetch] corpus already present at $CORPUS_DIR/longmemeval-s.yaml — skipping fetch"
  echo "[fetch] delete to re-fetch"
  exit 0
fi

echo "[fetch] downloading LongMemEval-S from HuggingFace..."
huggingface-cli download xiaowu0162/longmemeval --repo-type dataset \
  --local-dir "$CORPUS_DIR/longmemeval-source"

# The official dataset ships JSON; we convert to PLUR's scenario YAML shape.
# Conversion script is vendored from the plur monorepo at
# benchmark/scripts/import-longmemeval.ts and lives in this repo at
# scripts/import-longmemeval.ts.

echo "[fetch] converting to scenario YAML..."
npx tsx scripts/import-longmemeval.ts \
  --input "$CORPUS_DIR/longmemeval-source/data/longmemeval_s.json" \
  --output "$CORPUS_DIR/longmemeval-s.yaml"

echo "[fetch] done. Corpus at:"
ls -lh "$CORPUS_DIR/longmemeval-s.yaml"
