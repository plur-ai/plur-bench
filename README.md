# plur-bench

Reproducible benchmark harness for [PLUR.ai](https://plur.ai) memory engine, designed to run on a remote research machine (NVIDIA A100 recommended).

Runs a **fine-grained matrix** of `{embedder} × {reranker} × {intent_routing}` against published memory benchmarks (LongMemEval-S today, BEIR / MTEB-Memory later) and produces apples-to-apples comparison tables vs gbrain, mem0, Letta, Zep.

---

## TL;DR — start here

If you have Docker and an OpenAI key:

```bash
git clone https://github.com/plur-ai/plur-bench
cd plur-bench
cp .env.example .env                       # fill in OPENAI_API_KEY, ANTHROPIC_API_KEY
./scripts/fetch-corpus.sh                  # ~260 MB download
docker compose up benchmark-runner         # CPU runner
# or:
docker compose --profile gpu up benchmark-runner-gpu   # A100 / CUDA
```

The default matrix has **21 runs** covering all 5 embedders × 3 rerankers + ablations. On an A100 with GPU rerank, total wall time is ~30-60 min. On CPU, ~6-12 h.

Results land in `results/<label>/`. Run `python scripts/analyze.py results` for a comparison table.

---

## Prompt to paste into Claude Code / Codex

When you ssh into the research machine and open Claude Code or Codex in this repo, paste this:

> I'm running the PLUR memory benchmark on an A100 host. The matrix is defined in `config/matrix.yaml` (21 runs by default: 5 embedders × 3 rerankers + ablations). The corpus is LongMemEval-S (500 questions, real corpus, ~260 MB) at `corpus/longmemeval-s.yaml`.
>
> Please:
> 1. Verify the corpus is present (run `./scripts/fetch-corpus.sh` if not).
> 2. Confirm `.env` has `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` set.
> 3. Build the Docker image: `docker compose build benchmark-runner-gpu`.
> 4. Run the full matrix: `docker compose --profile gpu up benchmark-runner-gpu`.
> 5. As each run completes, the runner writes a `DONE` sentinel under `results/<label>/`. The matrix is resumable — if you stop and restart, completed runs are skipped.
> 6. When all 21 runs finish, run `python scripts/analyze.py results` and post the table here.
> 7. If any individual run fails (an `ERROR` sentinel appears), grab the stderr from the container logs and report which run + the error message.
>
> Don't change `config/matrix.yaml` or the harness in `benchmark/run.ts` without flagging me first — those are the configuration surfaces we want stable for reproducibility.
>
> The published reference numbers we compare to:
> - **gbrain** (Garry Tan): R@5 = 97.6% on LongMemEval-S full corpus, canonical-doc scoring, with `text-embedding-3-large` @ 1536 dims.
> - **gbrain BM25-only ablation**: R@5 = 19.8% (their published number for keyword-only baseline).
> - **plur.ai/benchmark.html**: 86.7% accuracy and 93% Hit@10 on a 30-question sample with Opus 4.5 as LLM-as-judge. Methodology footnote notes a 500-question run is needed for statistical confidence.

---

## What you get out

Per-run JSON + Markdown saved under `results/<label>/`:

```
results/
├── bm25-only-baseline/                       <commit>-<ts>.json + .md + DONE
├── bge-small-norerank/                       ...
├── bge-small-bge-rerank/                     ...
├── ...
└── openai-jina-rerank/                       ...
```

Plus a comparison table from `scripts/analyze.py`:

```
label                          embedder         reranker              R@5    R@1   Hit@10  Acc    p50ms
-----------------------------  ---------------  --------------------  -----  ----  ------  -----  ------
bm25-only-baseline             bge-small        off                   65.0   33.0  78.0    48.0   2934
bge-small-norerank             bge-small        off                   61.4   32.8  78.0    55.2   5477
bge-small-bge-rerank           bge-small        bge-reranker-v2-m3    71.4   45.8  82.0    58.4   69330
embedding-gemma-bge-rerank     embedding-gemma  bge-reranker-v2-m3    ...
openai-norerank                openai-3-large   off                   ...
openai-bge-rerank              openai-3-large   bge-reranker-v2-m3    ...

Reference baselines:
  plur.ai/benchmark.html : 86.7% accuracy, 93% Hit@10  (n=30, Opus LLM-judge)
  gbrain published       : 97.6% R@5                   (n=500 real, canonical-doc scoring)
  gbrain BM25-only       : 19.8% R@5                   (n=500 real, canonical-doc scoring)
```

---

## Repository structure

```
plur-bench/
├── README.md                # this file
├── Dockerfile               # node + pnpm + py + system deps
├── docker-compose.yml       # 3 profiles: default CPU, --profile gpu, --profile postgres
├── entrypoint.sh            # modes: matrix (default), single, shell
├── package.json             # depends on @plur-ai/core (published)
├── config/
│   └── matrix.yaml          # 21-run fine-grained default matrix
├── scripts/
│   ├── fetch-corpus.sh      # downloads LongMemEval-S from HuggingFace
│   ├── import-longmemeval.ts # converts HF JSON to PLUR scenario YAML
│   ├── run-matrix.ts        # resumable matrix runner with DONE sentinels
│   └── analyze.py           # aggregates results into comparison table
├── benchmark/
│   └── run.ts               # harness (vendored from plur monorepo; uses @plur-ai/core)
├── corpus/                  # fetched at setup (gitignored)
│   ├── fixture.yaml         # committed 30-question smoke corpus
│   └── .gitkeep
├── results/                 # benchmark outputs (gitignored)
│   └── .gitkeep
└── .env.example             # OPENAI_API_KEY, ANTHROPIC_API_KEY
```

---

## The matrix — what's in the default 21 runs

| Group | Runs | Why |
|---|---|---|
| **No-rerank baseline per embedder** | 5 | Isolates embedder quality. Shows the recall ceiling without cross-encoder boost. |
| **BGE-reranker stage per embedder** | 5 | Headline config — measures embedder × bge-reranker interaction. |
| **Jina-reranker stage per embedder** | 5 | Comparison vs BGE-reranker. Jina has 1024-token context vs BGE's 512 — better for long engrams. |
| **Intent-routing OFF ablation** | 2 | Quantifies intent-routing impact on bge-small and openai stacks. |
| **BM25-only baseline** | 1 | Lexical-only ablation. Compare against gbrain's published 19.8%. |
| **Semantic-only baseline** | 1 | Pure vector search ablation. |
| **BM25 with openai embeddings loaded** | 1 | Cost-control sanity: BM25 doesn't use the embeddings; latency should match bge-small BM25. |
| **TOTAL** | **20-21** | |

To run a subset, edit `config/matrix.yaml` — comment out unwanted lines.

---

## Scoring methodologies

The harness computes **all three** per run:

| Method | What it measures | Used by |
|---|---|---|
| **`deterministic`** | Does any `expected_keyword` substring appear in any top-K retrieved doc text? | PLUR Sprint 0 (lenient; inflates BM25 numbers) |
| **`canonical_doc`** | Is the LongMemEval-paper-designated evidence document ID in top-K? | **gbrain, Letta, Mem0, official LongMemEval paper** — this is the apples-to-apples metric |
| **`llm_judge`** | Could a Claude/GPT agent answer correctly using these retrieved docs? Score from 1-3 independent judges, averaged. | mem0 v2, plur.ai/benchmark.html (Opus 4.5 judge) |

**Comparison rules**:
- Don't compare to gbrain's 97.6% without using `canonical_doc`. The 65% we got with deterministic BM25 is inflated — gbrain's BM25 baseline is 19.8% under canonical scoring.
- Don't compare to plur.ai's 86.7% without using `llm_judge`. That number is end-to-end-answer correctness, not retrieval recall.
- `deterministic` is for internal ablations (cheap, fast, comparable across our own runs) — but not for external claims.

---

## Operating modes

| Command | What it does |
|---|---|
| `docker compose up benchmark-runner` | Run the matrix on CPU |
| `docker compose --profile gpu up benchmark-runner-gpu` | Run the matrix on GPU (A100 / CUDA, ~10-50× faster reranker) |
| `docker compose --profile postgres up postgres` | Spin up Postgres + pgvector for 3072d / halfvec experiments |
| `docker compose run --rm benchmark-runner shell` | Interactive shell inside the container |
| `docker compose run --rm benchmark-runner single` | Run one config (set EMBEDDER, RERANKER, INTENT, SCORING env vars) |

---

## Pinning the PLUR version under test

`package.json` depends on `@plur-ai/core` from npm. Default is `*` (latest). To pin to a specific version for reproducibility:

```bash
pnpm up @plur-ai/core@0.10.0
git commit -m "pin core 0.10.0 for v1 benchmark"
```

To test a branch instead of a published version, replace the `@plur-ai/core` dep in `package.json` with a `github:plur-ai/plur#branch-name` reference and rebuild.

---

## Resumability

Each run writes a `DONE` sentinel under `results/<label>/`. If you stop the container and start again, completed runs are skipped. To force re-run a config, delete its `DONE` sentinel.

If a run fails, an `ERROR` sentinel is written instead with the stderr message. The matrix continues with the next entry.

---

## Common operational notes

- **First run downloads the corpus** (~260 MB) and **model weights** (~500 MB for bge-reranker-v2-m3, ~280 MB for jina-reranker, ~100-300 MB for each local embedder). Total first-time data: ~3 GB. Subsequent runs are cached.
- **OpenAI tier costs money** (~$2-5 per full 500-question run with `text-embedding-3-large`). The matrix runs OpenAI configs last so you can stop early if budget runs out.
- **GPU reranker** uses onnxruntime-node-cuda — set `PLUR_ONNX_PROVIDER=cuda` (the compose file sets this for the gpu profile).
- **Out-of-memory crashes** during JSON cache writes are a known issue (V8 max string length). The Dockerfile sets `NODE_OPTIONS=--max-old-space-size=12288` (24 GB on GPU profile) to mitigate.

---

## Next steps for the harness

These belong in this repo, not the plur monorepo:

1. **`scripts/scoring/`**: implement the three scoring methods as post-processors that operate on the harness output JSON. Currently the harness only does `deterministic` inline. `canonical_doc` and `llm_judge` should run as a second pass over `results/<label>/<file>.json`.
2. **`scripts/import-longmemeval.ts`**: vendored from the plur monorepo. Verify it works with the latest HF dataset version.
3. **GPU reranker validation**: confirm `onnxruntime-node-cuda` actually accelerates bge-reranker-v2-m3 on the A100. There's a 10-50× claim that needs verification.

---

## License

Apache 2.0.
