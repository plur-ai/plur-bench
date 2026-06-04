# plur-bench

Reproducible benchmark harness for [PLUR.ai](https://plur.ai) memory engine.

Runs **per-question canonical-doc-scored** benchmarks on real LongMemEval-S — the same protocol gbrain, mem0, Letta, and the LongMemEval paper use. Sleep- and crash-resistant via per-question JSON checkpoints. Designed for an A100 research host but runs on any CPU with patience.

---

## What we already measured (2026-06-03 on a MacBook)

| Stack | R@5 | R@1 | R@10 | Notes |
|---|---|---|---|---|
| **PLUR BM25 alone** | **93.2%** | 82.8% | 97.2% | airgapped, 47ms/query — no embedder, no API |
| **PLUR hybrid (bge-small + RRF)** | **96.2%** | 89.4% | 97.8% | local 384d embedder, 35s/query CPU |
| **PLUR hybrid + bge-reranker** | TBD (running) | TBD | TBD | local cross-encoder, ~3 min/query CPU |
| gbrain published (BM25 baseline) | 19.8% | — | — | their reported ablation; methodology unclear |
| gbrain published (full hybrid + text-embedding-3-large) | **97.6%** | — | — | the headline number to beat |

**Headline**: PLUR's airgapped BM25 lands within **4.4 pp R@5** of gbrain's full hybrid stack. PLUR hybrid with a free 384d local embedder lands within **1.4 pp**. We expect the reranker to close the remaining gap.

Per-category from the hybrid run reveals where vector retrieval matters:

| Category | BM25 R@5 | Hybrid R@5 | Δ |
|---|---|---|---|
| single-session-assistant | 100.0% | 100.0% | 0 |
| **single-session-preference** | 70.0% | **93.3%** | **+23.3** ← biggest lift |
| single-session-user | 92.9% | 98.6% | +5.7 |
| temporal-reasoning | 88.0% | 92.5% | +4.5 |
| knowledge-update | 97.4% | 97.4% | 0 |
| multi-session | 98.5% | 97.0% | -1.5 (noise) |

---

## TL;DR — how to reproduce

```bash
git clone https://github.com/plur-ai/plur-bench
cd plur-bench
pnpm install
cp .env.example .env                            # fill in OPENAI_API_KEY if running openai-3-large
./scripts/fetch-corpus.sh                       # ~260 MB LongMemEval-S
caffeinate -i -s pnpm bm25                      # ~25s for all 500 questions
caffeinate -i -s pnpm hybrid                    # ~5 hours CPU (bge-small embedding)
caffeinate -i -s pnpm rerank                    # ~3 days CPU — recommend A100
```

Or in batches:

```bash
caffeinate -i -s pnpm rerank-batch-50           # first 50 questions; checkpoints persist
# stop at any time; resume with the same command — done questions are skipped
caffeinate -i -s pnpm rerank-batch-50           # restart picks up where you left off
```

Or Docker:

```bash
docker compose up benchmark-runner                          # CPU
docker compose --profile gpu up benchmark-runner-gpu        # A100
```

---

## Prompt to paste into Claude Code / Codex (research-machine workflow)

> I'm on the PLUR research machine running benchmarks. The repo is plur-bench. The harness is `benchmark/per-question.ts`. We've already measured:
> - BM25 alone: R@5 = 93.2% (47ms/query)
> - Hybrid (bge-small + RRF): R@5 = 96.2% (35s/query CPU)
>
> The remaining run is the **reranker** (PLUR hybrid + bge-reranker-v2-m3 on full 500 questions). On CPU this is ~3 days; on this A100 it should be ~3-5h with `onnxruntime-node-cuda`.
>
> Please:
> 1. Verify the corpus is at `corpus/longmemeval_s.json`. If not, run `./scripts/fetch-corpus.sh`.
> 2. Confirm GPU is visible: `nvidia-smi` should show the A100.
> 3. Run the rerank benchmark with checkpoints:
>    ```
>    PLUR_ONNX_PROVIDER=cuda PLUR_DISABLE_REACTIVATION=1 \
>      pnpm rerank
>    ```
> 4. Each completed question writes a JSON checkpoint to `results/rerank-cp/`. If the run is interrupted or the machine reboots, restart the same command — done questions are skipped.
> 5. When all 500 questions are done, the final summary table will print. Post the table here.
> 6. Cross-check that the per-category R@5 deltas vs hybrid baseline make sense: reranker should give the biggest lift on `single-session-preference` and `temporal-reasoning` (those still have room to grow).
>
> Reference targets:
> - gbrain published (BM25-only):           R@5 = 19.8%   (their methodology unclear)
> - gbrain published (hybrid + 3-large):    R@5 = 97.6%   ← the number to match
> - PLUR BM25-only (this harness):          R@5 = 93.2%
> - PLUR hybrid bge-small (this harness):   R@5 = 96.2%

---

## Methodology — what makes this comparable to gbrain

| Element | Choice | Why |
|---|---|---|
| **Corpus** | LongMemEval-S 500 questions from the official HuggingFace release | Same dataset gbrain published on |
| **Protocol** | per-question: each question gets its own isolated corpus (only its haystack) | This is what gbrain, mem0, Letta all use. **Combined-corpus protocol is dramatically harder and not what the LongMemEval paper specifies.** |
| **Scoring** | canonical_doc: an engram from `answer_session_ids` must be in top-K | gbrain's R@5 metric. Strict — not "any keyword in any retrieved text". |
| **Retrieval code** | PLUR's `searchEngrams` + `hybridSearchWithMeta` + `applyReranker` (vendored from `packages/core/src/`) | Tests the production code path users run |

---

## Repository structure

```
plur-bench/
├── README.md                # this file
├── Dockerfile               # node + pnpm + py + system deps
├── docker-compose.yml       # 3 profiles: cpu, gpu (A100), postgres
├── entrypoint.sh            # modes: matrix (default), single, shell
├── package.json
├── benchmark/
│   └── per-question.ts      # the working harness (per-question, canonical-doc, resumable)
├── src/plur-core/           # vendored PLUR retrieval code
│   ├── fts.ts               # searchEngrams (PLUR BM25)
│   ├── hybrid-search.ts     # rrfMerge, applyReranker, hybridSearchWithMeta
│   ├── embeddings.ts        # legacy cache-backed embedding search
│   ├── embedders/           # minilm, bge-small, bge-base, embedding-gemma, openai-3-large
│   ├── rerankers/           # bge-reranker-v2-m3, jina-reranker-v2-base
│   ├── schemas/             # Engram zod schema
│   ├── sync.ts logger.ts ...
├── config/
│   └── matrix.yaml          # for the matrix runner (optional, second-tier)
├── corpus/                  # fetched at setup (gitignored)
│   └── .gitkeep
├── results/                 # checkpoints + summaries (gitignored)
│   └── .gitkeep
└── .env.example             # OPENAI_API_KEY, ANTHROPIC_API_KEY (for llm-judge mode later)
```

---

## Checkpoint resume — how it works

`--checkpoint-dir <path>` is the key flag. Each completed question writes `<dir>/<question_id>.json`:

```json
{"question_id":"e47becba","category":"single-session-user","mode":"rerank","hit_1":true,"hit_5":true,"hit_10":true,"latency_ms":195234}
```

On startup the harness loads existing checkpoints into the running stats, then skips any question with a matching checkpoint. This means:

- **Sleep / lid close**: stops, resume seamlessly
- **Kill / crash**: stops, resume seamlessly
- **Reboot**: stops, resume seamlessly
- **Want to run in batches**: `--limit 50` then `--limit 100` then `--limit 150` — each pass processes only what's not yet checkpointed

Atomic write (`<file>.tmp` + rename) means a kill mid-write doesn't corrupt the checkpoint file.

---

## On the GPU rerank story

The reranker is a 568M-param cross-encoder. On CPU each query scores ~50 candidate (query, doc) pairs through the model — that's the 196 s/query observed locally. On A100:

- `onnxruntime-node-cuda` puts inference on GPU
- bge-reranker-v2-m3 in q8 quantization, batched 50 pairs per call → expected ~2-5 s/query
- Full 500 questions → ~30-60 min wall time

The Dockerfile builds with `onnxruntime-node` by default; for GPU set `PLUR_ONNX_PROVIDER=cuda` and the compose `gpu` profile mounts NVIDIA devices.

---

## Next bench-repo improvements (for the colleague)

1. **GPU verification** — confirm `onnxruntime-node-cuda` actually accelerates bge-reranker-v2-m3 on the A100 (the 10-50× claim needs a measurement)
2. **LLM-as-judge scoring mode** — `--scoring llm_judge` would re-score the existing canonical_doc results by asking Claude/GPT whether an agent could answer from the retrieved docs. That matches plur.ai/benchmark.html's 86.7% methodology and would close the comparison.
3. **OpenAI-3-large run** — `PLUR_EMBEDDER=openai-3-large` with the Matryoshka 1536d truncation we discussed. Expected R@5 ≈ 97-98% (matching or beating gbrain's headline).
4. **`plur sync --reembed` integration** — currently we re-embed per question; on the A100 this is fine but could be cached across the corpus if memory allows.

---

## License

Apache 2.0.
