# plur-bench

Reproducible benchmark harness for [PLUR.ai](https://plur.ai) memory engine, designed to run on a remote research machine (NVIDIA A100 recommended).

Runs the full matrix of `{embedder} × {reranker} × {intent_routing} × {scoring_method}` against published memory benchmarks (LongMemEval-S today, BEIR / MTEB-Memory later) and produces apples-to-apples comparison tables vs gbrain, mem0, Letta, Zep.

## Why this exists

Sprint 0 benchmark work uncovered two structural needs:

1. **Local benchmarking is too slow** — running 500 questions × multiple variants saturates a laptop for days. An A100 box does it in hours.
2. **Methodology has to be explicit** — the same memory system scores wildly differently under "keyword-match" vs "canonical-document retrieval" vs "LLM-as-judge". Reports without methodology footnotes mislead.

This harness pins every variable so the reported numbers can be reproduced exactly.

## Repository structure

```
plur-bench/
├── README.md                # this file
├── Dockerfile               # node + pnpm + py + system deps
├── docker-compose.yml       # benchmark runner (+ optional postgres-pgvector)
├── entrypoint.sh            # runs the matrix from config/matrix.yaml
├── package.json             # depends on @plur-ai/core (published)
├── config/
│   ├── matrix.yaml          # which configs to run
│   └── scoring.yaml         # scoring method definitions
├── scripts/
│   ├── fetch-corpus.sh      # downloads LongMemEval-S from HuggingFace
│   ├── run-matrix.ts        # main matrix runner
│   ├── analyze.py           # aggregates results into comparison tables
│   └── publish.sh           # pushes results to a results/ dir
├── benchmark/
│   ├── run.ts               # the harness itself (vendored from plur monorepo)
│   └── scoring/             # deterministic + canonical-doc + llm-judge
│       ├── deterministic.ts
│       ├── canonical-doc.ts
│       └── llm-judge.ts
├── corpus/                  # corpus YAML (gitignored — fetched at setup)
│   └── .gitkeep
├── results/                 # benchmark outputs (gitignored)
│   └── .gitkeep
└── .env.example             # OPENAI_API_KEY, ANTHROPIC_API_KEY (for judge)
```

## Quick start

```bash
# 1. Fetch the corpus (LongMemEval-S, ~260 MB)
./scripts/fetch-corpus.sh

# 2. Copy and fill .env
cp .env.example .env
# (edit .env with OPENAI_API_KEY, ANTHROPIC_API_KEY)

# 3. Run the matrix in docker
docker compose up benchmark-runner

# 4. View results
ls results/
python scripts/analyze.py
```

## The matrix

See `config/matrix.yaml`. Each entry is a tuple:

| Field | Examples |
|---|---|
| `embedder` | `bge-small`, `bge-base`, `embedding-gemma`, `openai-3-large` |
| `reranker` | `off`, `bge-reranker-v2-m3`, `jina-reranker-v2-base` |
| `intent_routing` | `on`, `off` |
| `scoring` | `deterministic`, `canonical_doc`, `llm_judge` |

Default matrix runs **24 combinations** (4 embedders × 3 rerankers × 2 intent × 1 scoring) but is configurable.

## Scoring methodologies

| Method | What it measures | Used by |
|---|---|---|
| `deterministic` | Does any `expected_keyword` substring appear in any top-K retrieved doc? | PLUR Sprint 0 (lenient) |
| `canonical_doc` | Is the LongMemEval-paper-designated evidence document in top-K? | gbrain, Letta, Mem0, the LongMemEval paper |
| `llm_judge` | Could a Claude/GPT agent give the right answer from these retrieved docs? | mem0 v2, plur.ai (Opus judge cited in plur.ai/benchmark.html) |

All three are computed and reported per run. **Don't compare a number to gbrain's 97.6% without using `canonical_doc` scoring.**

## Running on the A100 machine

```bash
# On the A100 host, after cloning this repo:
docker compose up benchmark-runner

# Or, if you want to attach a GPU for the reranker:
docker compose --profile gpu up benchmark-runner-gpu
```

The GPU profile uses `nvidia/cuda` base image + onnxruntime-node-cuda for ~10-50x reranker speedup on bge-reranker-v2-m3.

## Updating PLUR version under test

`package.json` pins `@plur-ai/core` at a specific version. To test a newer version:

```bash
pnpm up @plur-ai/core
```

To test a branch instead of a published version, see `Dockerfile` for the `BUILD_FROM_BRANCH` build arg.

## Maintainer notes

- The harness deliberately uses `@plur-ai/core` from npm rather than a path import. This means CI and local runs are testing the SAME bits that ship to users.
- Results are stored under `results/<timestamp>-<embedder>-<reranker>-<intent>-<scoring>/` for easy comparison.
- `scripts/analyze.py` produces a comparison table grouped by scoring method.

## License

Apache 2.0. Same as PLUR core.
