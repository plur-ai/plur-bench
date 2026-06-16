#!/usr/bin/env bash
# Fetch LongMemEval-S from HuggingFace, verify its integrity (issue #9), and
# place it where the harness reads it.
#
# Usage: ./scripts/fetch-corpus.sh
#
# Outputs:
#   corpus/longmemeval_s.json   the source JSON the per-question harness reads
#                               (corpus/longmemeval_s.json — see DEFAULT_CORPUS)
#   corpus/longmemeval-s.yaml   scenario YAML the matrix runner consumes
#
# Integrity: the downloaded JSON is verified against the sha256 pinned in
# config/datasets.yaml. A corrupt, partial, or wrong file fails the run. If the
# dataset is not yet pinned, the computed digest is printed and the script stops
# so you can record it — it never silently accepts unverified bytes.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CORPUS_DIR="$ROOT/corpus"
SOURCE_DIR="$CORPUS_DIR/longmemeval-source"
SOURCE_JSON="$SOURCE_DIR/data/longmemeval_s.json"
CORPUS_JSON="$CORPUS_DIR/longmemeval_s.json"
CORPUS_YAML="$CORPUS_DIR/longmemeval-s.yaml"
mkdir -p "$CORPUS_DIR"

# 1. Download (skip if the source file is already present).
if [ -f "$SOURCE_JSON" ]; then
  echo "[fetch] source already present at $SOURCE_JSON — skipping download"
else
  echo "[fetch] downloading LongMemEval-S from HuggingFace..."
  huggingface-cli download xiaowu0162/longmemeval --repo-type dataset \
    --local-dir "$SOURCE_DIR"
fi

if [ ! -f "$SOURCE_JSON" ]; then
  echo "[fatal] expected $SOURCE_JSON after download — not found" >&2
  exit 1
fi

# 2. Place the JSON where the harness reads it (corpus/longmemeval_s.json).
cp -f "$SOURCE_JSON" "$CORPUS_JSON"

# 3. Verify integrity against the pin in config/datasets.yaml.
echo "[fetch] verifying corpus integrity..."
set +e
npx tsx "$ROOT/scripts/verify-corpus.ts" --dataset longmemeval-s
rc=$?
set -e
case "$rc" in
  0) echo "[fetch] integrity OK" ;;
  2) echo "[fetch] corpus is UNPINNED — record the digest above in config/datasets.yaml, then re-run." >&2
     exit 2 ;;
  *) echo "[fetch] integrity check FAILED (exit $rc) — refusing to use this corpus." >&2
     exit "$rc" ;;
esac

# 4. Convert to the scenario YAML the matrix runner consumes.
echo "[fetch] converting to scenario YAML..."
npx tsx "$ROOT/scripts/import-longmemeval.ts" \
  --input "$SOURCE_JSON" \
  --output "$CORPUS_YAML"

echo "[fetch] done."
ls -lh "$CORPUS_JSON" "$CORPUS_YAML"
