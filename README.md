# plur-bench

Reproducible benchmark harness for [PLUR.ai](https://plur.ai) memory engine.

Runs **per-question canonical-doc-scored** benchmarks on real LongMemEval-S — the same protocol gbrain, mem0, Letta, and the LongMemEval paper use. Sleep- and crash-resistant via per-question JSON checkpoints. Designed for an A100 research host but runs on any CPU with patience.

---

## Headline result (LongMemEval-S, N=500, chunk granularity)

Measured with this harness using PLUR's vendored production retrieval code, at
**chunk granularity** — the only setting comparable to gbrain (see
[Granularity](#granularity--the-comparability-lever)).

| Stack | R@1 | R@5 | R@10 | Notes |
|---|---|---|---|---|
| PLUR BM25 alone (airgapped) | — | 92.2% | — | no embedder, no API |
| PLUR hybrid + bge-reranker (airgapped) | — | **97.6%** | — | local cross-encoder |
| PLUR hybrid, openai-3-large (control) | 89.2% | 97.0% | 98.8% | gbrain's embedder + unit |
| gbrain published (vector / hybrid) | — | 97.4% / 97.6% | — | the published reference |

**PLUR matches the best published open retrieval result on LongMemEval.** The
harness was validated against gbrain's number (#4): run under gbrain's embedder
and unit, PLUR reproduces **97.0% R@5** vs their 97.4–97.6% — within 1 pp.

> These are **Recall@K** (retrieval) figures: the fraction of questions whose
> ground-truth evidence lands in the top-K. That is *not* the same axis as the
> end-to-end answer-accuracy numbers other systems headline (mem0/Mastra ~94–95%);
> the two are not directly comparable. An LLM-judge accuracy tier is available
> via `--scoring llm_judge` — see [Scoring modes](#scoring-modes--retrieval-vs-end-to-end-accuracy).

> **Why chunk granularity.** Earlier turn-granularity numbers (BM25 93.2%, hybrid
> 96.2%) are *not* comparable to gbrain — finer units make "a unit from the right
> session is in the top-5" easier to hit. gbrain indexes one ~300-word chunk per
> session; matching that (#3) was the prerequisite for any honest comparison, and
> the harness equivalence was then validated (#4). Always publish chunk-granularity
> numbers against gbrain.

Per-category, from the validated openai-3-large control run (hybrid, chunk):

| Category | N | R@1 | R@5 | R@10 |
|---|---|---|---|---|
| knowledge-update | 78 | 96.2% | 98.7% | 100.0% |
| multi-session | 133 | 93.2% | 97.7% | 99.2% |
| single-session-assistant | 56 | 100.0% | 100.0% | 100.0% |
| single-session-preference | 30 | 63.3% | 93.3% | 96.7% |
| single-session-user | 70 | 88.6% | 98.6% | 100.0% |
| temporal-reasoning | 133 | 82.7% | 94.0% | 97.0% |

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
| **Corpus** | LongMemEval-S 500 questions from the official HuggingFace release, sha256-pinned in `config/datasets.yaml` | Same dataset gbrain published on; the pin makes runs byte-reproducible — see [Corpus integrity](#corpus-integrity--reproducibility) |
| **Protocol** | per-question: each question gets its own isolated corpus (only its haystack) | This is what gbrain, mem0, Letta all use. **Combined-corpus protocol is dramatically harder and not what the LongMemEval paper specifies.** |
| **Scoring** | canonical_doc: a retrieved unit from `answer_session_ids` must be in top-K | Same hit definition gbrain uses (session-membership). |
| **Granularity** | what a "unit" is — `--granularity turn\|chunk\|session` | **The lever that makes scores comparable.** gbrain = chunk. Default `turn` is *not* comparable. See below. |
| **Session dedup** | `--dedup-sessions` collapses top-K to distinct sessions before scoring | Matches gbrain's best-per-page; off by default. See [Session dedup](#session-dedup--exact-best-per-page-parity). |
| **Retrieval code** | PLUR's `searchEngrams` + `hybridSearchWithMeta` + `applyReranker` (vendored from `packages/core/src/`) | Tests the production code path users run |

---

## Corpus integrity & reproducibility

A benchmark number means nothing unless two people can prove they ran on the
**same bytes**. `config/datasets.yaml` is the single source of truth for each
corpus — its source, the file the harness reads, its license, question count,
and a pinned **sha256**:

```yaml
datasets:
  longmemeval-s:
    name: LongMemEval-S
    source: hf:xiaowu0162/longmemeval
    file: data/longmemeval_s.json        # path within the HuggingFace repo
    local: corpus/longmemeval_s.json     # where the harness reads it
    sha256: ""                           # pinned digest (empty = not yet pinned)
    n_questions: 500
```

- **Fetch verifies.** `./scripts/fetch-corpus.sh` downloads the corpus, places it
  at `corpus/longmemeval_s.json`, and checks its sha256 against the pin. A
  corrupt, partial, or wrong file **fails the run**; it never silently accepts
  unverified bytes.
- **First-run pinning.** Until `sha256` is filled, fetch/verify prints the
  computed digest and stops (`UNPINNED`). Confirm it is the official release,
  paste the digest into `config/datasets.yaml`, commit — from then on every run
  is gated against it.
- **Every run is traceable.** The harness logs `corpus_sha256=…` at load and, if
  the dataset is pinned, confirms the match (or warns loudly on mismatch). This
  digest is what #7 embeds in each run manifest as `dataset.sha256`.

```bash
pnpm verify-corpus                       # check corpus/longmemeval_s.json against the pin
# or an arbitrary file:
npx tsx scripts/verify-corpus.ts --file <path> --expect <sha256>
```

Exit codes: `0` match · `1` mismatch · `2` unpinned (digest printed) · `3` missing/args.

LongMemEval ships several variants (`longmemeval-cleaned`, `longmemeval-v2`); we
pin the exact file we measured on rather than tracking "latest" — see the
comments in `config/datasets.yaml`.

---

## Methodology metadata & run manifests

A number is only comparable to another if you can see exactly how each was
produced. The Zep↔mem0 dispute is the cautionary tale: their scores for each
other diverged by up to 25 pp purely from adapter/judge/protocol differences.
So every run records its full methodology.

Each run writes **`results/<run-id>/manifest.json`** — the citable artifact —
containing a versioned methodology block plus the aggregate and per-category
stats:

```json
{
  "schema_version": 1,
  "dataset":     { "name": "longmemeval_s", "sha256": "…", "source": "hf:xiaowu0162/longmemeval", "n_questions": 500 },
  "protocol":    { "style": "per-question", "granularity": "chunk", "top_k": 10, "session_dedup": false },
  "system":      { "name": "plur", "mode": "hybrid", "embedder": "bge-small-en-v1.5", "reranker": null, "vendored_core_ref": null, "adapter_config": {} },
  "scoring":     { "metric": "canonical_doc_r@k", "judge_model": null, "judge_prompt_sha256": null, "runs": 1 },
  "environment": { "harness_git_sha": "…", "node": "v22.…", "os": "darwin 25.…", "hardware": "…", "lockfile_sha256": "…" },
  "comparability": { "target": null, "caveats": [] }
}
```

- **Methodology hash.** A short fingerprint over the *protocol-affecting* fields
  (dataset, protocol, system, scoring metric/judge — **not** environment or run
  counts, so two machines on the same protocol agree). It is stamped into every
  per-question checkpoint.
- **Mixed-protocol guard.** On resume, a checkpoint whose stamped hash differs
  from the current run is **rejected** — you cannot accidentally pool results
  measured under different settings into one directory. (Checkpoints written
  before this stamping warn rather than reject.)
- The `dataset.sha256` is the corpus pin from [Corpus integrity](#corpus-integrity--reproducibility);
  `comparability.target` will reference the published-numbers registry once #8
  lands.

---

## Scoring modes — retrieval vs end-to-end accuracy

`--scoring` selects what a "correct" answer means:

| Mode | Measures | Cost | When |
|---|---|---|---|
| `canonical_doc` (default) | Recall@K — did a unit from an answer session land in top-K | free, offline | retrieval quality; gbrain comparison |
| `llm_judge` | end-to-end answer accuracy — a judge model rules the generated answer correct/incorrect | paid API (or mock) | comparison vs mem0/Zep/Letta/Mastra headline numbers |

The two are **different axes** and not interchangeable — `canonical_doc` is
retrieval recall; `llm_judge` is answer accuracy.

**llm_judge pipeline:** the top-K retrieved units are formatted into a context
block → an answer model generates a prediction → a judge model rules it
correct/incorrect against the gold answer, repeated `--runs N` times for
accuracy ± SD (binary correct/incorrect, mean over questions; matches mem0's
paper protocol).

```bash
# offline, no API key — deterministic mock judge (CI / smoke):
PLUR_JUDGE=mock pnpm bm25 --scoring llm_judge --runs 3

# real judge (default gpt-4o) + answer model (default gpt-4o-mini):
OPENAI_API_KEY=sk-… pnpm hybrid --scoring llm_judge --runs 10
```

- **Pluggable judges** (`src/plur-core/judges/`, mirrors embedders/rerankers):
  `PLUR_JUDGE=openai|anthropic|mock`, `PLUR_JUDGE_MODEL`, `PLUR_ANSWER_MODEL`.
  Anthropic is a stub; swapping providers is config-only.
- **Versioned judge prompt** — `config/prompts/judge-binary-v1.txt`; its sha256
  is recorded in `methodology.scoring.judge_prompt_sha256`.
- **API-key gated** — `--scoring llm_judge` with the OpenAI judge exits cleanly
  if `OPENAI_API_KEY` is unset; tests and CI never require a key (mock judge).
- **Resumable** — per-question judge verdicts are checkpointed; raising `--runs`
  re-judges, a smaller dir is transparently upgraded. The manifest carries
  `accuracy` (mean ± SD, per-run) and `cost` (tokens in/out).

### Control baselines

Two honest control rows the field tends to omit (both `--scoring llm_judge` only):

| `--mode` | The answer model sees | Establishes |
|---|---|---|
| `full-context` | the **entire haystack**, no retrieval | the ceiling — on LOCOMO this beats mem0's own system (72.9 vs 68.4 J) |
| `no-memory` | the **question only** | the floor — what the model already knows without any history |

```bash
PLUR_JUDGE=mock pnpm full-context   # or pnpm no-memory
```

- They do **no retrieval**, so Recall@K is `null` in the manifest (not `0%` — it
  is not applicable). Accuracy is the figure; **token cost** is the point:
  full-context sends ~115k tokens/question on LongMemEval-S, PLUR retrieves a few
  hundred. That efficiency gap is the headline these controls exist to expose.
- Manifests carry `system.name = "control:full-context" | "control:no-memory"`
  so the comparison report (#8) renders them as reference rows in every
  LLM-judge table.

---

## Granularity — the comparability lever

How a conversation is sliced into search units decides what the numbers *mean*.
Controlled with `--granularity`:

| Mode | Search unit | When to use |
|---|---|---|
| `turn` (default) | one unit per chat message | PLUR's original runs; keeps prior numbers reproducible |
| `chunk` | one ~300-word slice per session (50-word overlap) | **gbrain comparison** — matches gbrain's indexing exactly |
| `session` | one unit per whole session | coarse control; only meaningful for `bm25` (vector modes truncate long sessions at the embedding model's context limit) |

`chunk` mode reproduces gbrain **v0.28.8**'s chunker — 300-word slices, 50-word
overlap, 6000-character cap (their `src/core/chunkers/recursive.ts`). (gbrain's
contextual-retrieval feature shipped later, in v0.40.3.0, so the published 97.6%
is plain chunk-hybrid — no special wrapper to replicate.)

```bash
pnpm bm25:chunk        # or: pnpm hybrid:chunk / pnpm rerank:chunk
# equivalently:
npx tsx benchmark/per-question.ts --mode bm25 --granularity chunk --checkpoint-dir results/bm25-chunk-cp
```

Checkpoints are namespaced per granularity, so chunk and turn runs can share a
results directory without overwriting each other.

> **Only `chunk`-granularity numbers should be published against gbrain.** Track:
> #3 (this granularity fix) and #4 (proving the harness reproduces gbrain's 97.6%
> by running `openai-3-large` at chunk granularity before trusting the airgapped
> bge-small number).

---

## Session dedup — exact best-per-page parity

Granularity matches the *ingestion* unit; this matches the *scoring* unit. At
chunk granularity a single long session can occupy several of the top-K slots,
so a raw top-5 might cover only 2–3 *distinct* sessions. gbrain dedups to the
best chunk per page (its `best_per_page` CTE) **before** applying the limit, so
its top-K always represents K distinct sessions. Without dedup, plur-bench's
R@K is therefore slightly *conservative* relative to gbrain.

`--dedup-sessions` collapses the ranked results to the highest-ranked unit per
session before scoring, restoring exact protocol parity:

```bash
pnpm bm25:chunk:dedup     # or: pnpm hybrid:chunk:dedup / pnpm rerank:chunk:dedup
# equivalently:
npx tsx benchmark/per-question.ts --mode hybrid --granularity chunk --dedup-sessions \
  --checkpoint-dir results/hybrid-chunk-dedup-cp
```

Properties (see `benchmark/dedup.test.ts`):

- **Default off** — existing checkpointed runs stay reproducible.
- **`hit_1` is unchanged** — the top-ranked session is never moved.
- **`hit_5` / `hit_10` can only rise** — dedup never hides a session, so the
  number is `>=` the non-dedup number; it removes a downward bias, it does not
  flatter PLUR beyond gbrain's own rule.
- **No-op at `session` granularity** (units are already one per session); the
  effect is largest at `chunk`.

Checkpoints are namespaced by both granularity and dedup, so dedup and non-dedup
runs can share a results directory without overwriting each other.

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
└── .env.example             # OPENAI_API_KEY (openai-3-large + llm_judge), etc.
```

---

## Checkpoint resume — how it works

`--checkpoint-dir <path>` is the key flag. Each completed question writes
`<dir>/<question_id>[.<granularity>][.dedup].json` (the `turn`, non-dedup run
keeps the legacy `<question_id>.json` name):

```json
{"question_id":"e47becba","category":"single-session-user","mode":"rerank","granularity":"chunk","dedup_sessions":true,"hit_1":true,"hit_5":true,"hit_10":true,"latency_ms":195234}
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
2. **LLM-as-judge scoring mode** — ✅ shipped: `--scoring llm_judge` (see [Scoring modes](#scoring-modes--retrieval-vs-end-to-end-accuracy)). Remaining: run it with a real judge on the full corpus and record the accuracy figure.
3. **OpenAI-3-large run** — `PLUR_EMBEDDER=openai-3-large` with the Matryoshka 1536d truncation we discussed. Expected R@5 ≈ 97-98% (matching or beating gbrain's headline).
4. **`plur sync --reembed` integration** — currently we re-embed per question; on the A100 this is fine but could be cached across the corpus if memory allows.

---

## License

Apache 2.0.
