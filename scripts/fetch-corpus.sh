#!/usr/bin/env bash
# Fetch LongMemEval-S corpus from HuggingFace and convert to PLUR scenario YAML.
#
# Usage: ./scripts/fetch-corpus.sh
#
# Output:
#   - corpus/longmemeval_s.json (official LongMemEval-S JSON)
#   - corpus/longmemeval-s.yaml (~260 MB, converted scenario YAML)

set -euo pipefail

CORPUS_DIR="$(dirname "$0")/../corpus"
JSON_OUT="$CORPUS_DIR/longmemeval_s.json"
YAML_OUT="$CORPUS_DIR/longmemeval-s.yaml"
mkdir -p "$CORPUS_DIR"

if [ -f "$JSON_OUT" ] && [ -f "$YAML_OUT" ]; then
  echo "[fetch] corpus already present at $JSON_OUT and $YAML_OUT — skipping fetch"
  echo "[fetch] delete to re-fetch"
  exit 0
fi

echo "[fetch] downloading LongMemEval-S from HuggingFace..."
if command -v hf >/dev/null 2>&1; then
  hf download xiaowu0162/longmemeval --repo-type dataset \
    --local-dir "$CORPUS_DIR/longmemeval-source"
elif command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download xiaowu0162/longmemeval --repo-type dataset \
    --local-dir "$CORPUS_DIR/longmemeval-source"
else
  echo "[fetch] Hugging Face CLI not found; installing via pip..."
  python3 -m pip install --user --quiet huggingface_hub
  export PATH="$HOME/.local/bin:$PATH"
  if ! command -v hf >/dev/null 2>&1; then
    echo "[fetch] failed: installed huggingface_hub but 'hf' is still unavailable"
    echo "[fetch] ensure \$HOME/.local/bin is on PATH and retry"
    exit 1
  fi
  hf download xiaowu0162/longmemeval --repo-type dataset \
    --local-dir "$CORPUS_DIR/longmemeval-source"
fi

SRC_JSON="$(find "$CORPUS_DIR/longmemeval-source" -maxdepth 3 -type f \( -name 'longmemeval_s.json' -o -name 'longmemeval_s' \) | head -n 1 || true)"
if [ -z "$SRC_JSON" ]; then
  echo "[fetch] failed: could not find longmemeval_s.json after download"
  exit 1
fi

cp "$SRC_JSON" "$JSON_OUT"

# The official dataset ships JSON; we convert to PLUR's scenario YAML shape.
# Conversion script is vendored from the plur monorepo at
# benchmark/scripts/import-longmemeval.ts and lives in this repo at
# scripts/import-longmemeval.ts.

echo "[fetch] converting to scenario YAML..."
npx tsx scripts/import-longmemeval.ts \
  --input "$SRC_JSON" \
  --output "$YAML_OUT"

echo "[fetch] done. Corpus at:"
ls -lh "$JSON_OUT" "$YAML_OUT"
