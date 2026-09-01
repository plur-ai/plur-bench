# plur-bench tutorial & researcher onboarding

This guide takes a new researcher from zero to running, reading, and trusting
plur-bench results. It explains **what the benchmarks measure**, **how to run
them**, and **how to keep numbers honest and comparable**.

Companion docs: the precise metric definitions live in
[`3-knowledge` glossary](../README.md) and the in-repo
[methodology section of the README](../README.md#methodology-metadata--run-manifests);
the adapter design is in [`docs/lane-b-adapters.md`](lane-b-adapters.md). This
tutorial is the narrative path through all of it.

---

## 1. What plur-bench is

plur-bench measures how well a memory system retrieves and answers from long
conversation histories, on **LongMemEval-S** and **LOCOMO**. It exists so that
PLUR's numbers are *comparable by construction* to competitors', rather than
quoted across incompatible setups.

There are two lanes:

- **Lane A** — run **PLUR** under each competitor's *published* protocol and
  compare to their printed figure. (Complete and on `main`.)
- **Lane B** — run the **competitors' own code** inside plur-bench under an
  identical protocol, via a `MemorySystem` adapter layer. (On the `feat/lane-b`
  branch; see §8.)

The harness is TypeScript, run with `tsx`; competitor systems (Python) run in
subprocesses.

---

## 2. The metrics — read this before trusting any number

There are **two metric families, on different axes. They are never comparable to
each other.** Conflating them is precisely the error behind the public
Zep↔mem0 dispute.

| Family | What it measures | How |
|---|---|---|
| **Recall@K (R@K)** | *Retrieval*: did the evidence land in the top-K results? | Pure retrieval; no answer generated |
| **Accuracy** | *End-to-end*: is the produced answer correct? | An LLM judge grades the generated answer |

- **R@1 / R@5 / R@10** — was the correct evidence ranked first / in the top 5 /
  top 10. R@K rises with K by construction.
- A "97.6% R@5" and a "94% accuracy" sit on different axes. The report renders
  them in **two separate tables** so they can never be put in one row.

Supporting terms (full definitions in the glossary):

- **Session** — one complete conversation. The unit of *correctness*: a
  retrieval is a "hit" if it points to a session that actually contains the
  answer (`answer_session_ids`).
- **Unit** — the atom the retriever indexes (a turn, a chunk, or a whole
  session). One session is sliced into one or more units. Chosen by
  `--granularity`.
- **canonical_doc scoring** — a hit = at least one retrieved unit from a
  ground-truth answer session is in the top-K. The default, free, offline.
- **Granularity** (`--granularity turn|chunk|session`) — **the comparability
  lever.** gbrain indexes at `chunk` (≈300-word slices); turn granularity makes
  the target easier and is *not* comparable. **Always use `chunk` for gbrain
  comparisons.**
- **Session dedup** (`--dedup-sessions`) — collapse top-K to one unit per
  session before scoring (gbrain's best-per-page). Off by default; only raises
  R@5/R@10, never R@1.
- **LLM judge** — the model that grades free-form answers (default `gpt-4o`).
  The judge model and retrieval depth can move a score ~25 pp, so both are
  recorded in the manifest.
- **Controls** — `full-context` (the model sees the whole haystack — the
  ceiling) and `no-memory` (question only — the floor). Mandatory reference rows
  in any accuracy table.

---

## 3. Setup

```bash
git clone https://github.com/plur-ai/plur-bench
cd plur-bench
pnpm install
cp .env.example .env        # set OPENAI_API_KEY only if you'll run openai-3-large or llm_judge
```

Requirements: Node ≥ 22, pnpm. A GPU (A100) is recommended for the reranker;
everything else runs on CPU. No API key is needed for the default
(retrieval, canonical_doc) runs.

### Fetch the corpus (verified)

```bash
./scripts/fetch-corpus.sh    # downloads LongMemEval-S (~260 MB) and verifies its sha256
```

The script checks the download against the pin in `config/datasets.yaml`. If the
dataset is **UNPINNED** (first time), it prints the computed digest and stops —
confirm it is the official file, paste the digest into `config/datasets.yaml`,
and re-run (this is issue #23). LOCOMO is **not** auto-fetched (CC BY-NC); see §7.

---

## 4. Running retrieval benchmarks (R@K)

The three retrieval stacks, at chunk granularity (the comparable setting):

```bash
pnpm bm25:chunk        # classical keyword baseline (no embedder, no API)
pnpm hybrid:chunk      # BM25 + bge-small vectors, fused with RRF
pnpm rerank:chunk      # hybrid + bge-reranker-v2-m3 cross-encoder (A100 recommended)
```

Frontier embedder (matches gbrain's `text-embedding-3-large`; needs `OPENAI_API_KEY`):

```bash
PLUR_EMBEDDER=openai-3-large PLUR_OPENAI_3_LARGE_DIM=1536 pnpm rerank:chunk
```

Exact gbrain best-per-page parity (adds `--dedup-sessions`):

```bash
pnpm bm25:chunk:dedup    #  or hybrid:chunk:dedup / rerank:chunk:dedup
```

Runs are **resumable**: every question writes a checkpoint, so re-running the
same command skips completed questions. Use `--limit N` for a quick batch:

```bash
pnpm rerank:chunk --limit 50
```

The console prints a per-category R@1/R@5/R@10 table at the end. The citable
artifact is the manifest (§6).

---

## 5. Running accuracy benchmarks (LLM-judge)

`--scoring llm_judge` formats the top-K context, generates an answer, and has a
judge grade it against the gold answer — repeated `--runs N` for accuracy ± SD.

```bash
# Offline dry-run (no API key, deterministic mock judge) — use this to learn the flow:
PLUR_JUDGE=mock pnpm bm25:chunk --scoring llm_judge

# Real judge (default gpt-4o judge, gpt-4o-mini answerer):
OPENAI_API_KEY=… pnpm rerank:chunk --scoring llm_judge --runs 10
```

Controls (mandatory reference rows; `llm_judge` only):

```bash
pnpm full-context          # the ceiling — the model sees the whole haystack
pnpm no-memory             # the floor — question only
```

Knobs: `PLUR_JUDGE=openai|anthropic|mock`, `PLUR_JUDGE_MODEL`,
`PLUR_ANSWER_MODEL`. Without `OPENAI_API_KEY`, the OpenAI judge exits with a
clear message — no run is silently mis-scored.

---

## 6. Reading the output — the manifest and the report

Each run writes **`results/<run-id>/manifest.json`** — the citable artifact. It
carries the full methodology:

```jsonc
{
  "methodology": {
    "dataset":  { "name": "...", "sha256": "...", "n_questions": 500 },
    "protocol": { "granularity": "chunk", "top_k": 10, "session_dedup": false },
    "system":   { "name": "plur", "mode": "rerank", "embedder": "...", "adapter_config": {...} },
    "scoring":  { "metric": "...", "judge_model": "...", "judge_prompt_sha256": "..." }
  },
  "methodology_hash": "…",        // protocol fingerprint, also stamped in every checkpoint
  "stats":    { "overall": { "r_at_5": 0.976, ... }, "per_category": [...] },
  "accuracy": { "mean": …, "sd": …, "per_run": [...] },   // llm_judge only
  "cost":     { "tokens_in": …, "tokens_out": … },        // llm_judge only
  "locally_reproducible": true
}
```

Two guarantees worth understanding:

- **Methodology hash** — a fingerprint of the protocol-affecting fields. On
  resume, a checkpoint whose hash differs from the current run is **rejected**,
  so you cannot pool results measured under different settings.
- **`locally_reproducible`** — `false` for hosted-adapter runs that need an API
  key; the report flags these.

Regenerate the README comparison tables from all manifests + the published
registry:

```bash
pnpm report     # splices the comparison section between the README markers (deterministic)
```

The registry of competitor numbers is `config/published-numbers.yaml`; each
entry has a source URL and is marked `verified: false` if its source is not a
stable primary one. The report flags each of *our* runs against its declared
`comparability.target` (`comparable` / `protocol-differs: <field>`).

---

## 7. LOCOMO and the mem0-paper preset

LOCOMO lets us compare to mem0's paper. It is **CC BY-NC** and not vendored —
fetch `locomo10.json` yourself and point the harness at it.

```bash
# Once you have the file (config/datasets.yaml `locomo` entry → corpus/locomo10.json):
PLUR_JUDGE=mock pnpm bm25 --corpus locomo --preset mem0-paper --scoring llm_judge
```

`--preset mem0-paper` pins the comparability-critical choices from
arXiv:2504.19413: `llm_judge`, `--runs 10`, `--top-k 30`, `gpt-4o-mini`
judge+answer, category-5 (adversarial) excluded, and
`comparability.target = mem0-paper-locomo`. Explicit flags still override.

> Mandatory for any LOCOMO table: include `full-context` — LOCOMO conversations
> fit a context window, so the full-context control tends to beat memory systems.

---

## 8. Running competitors in-harness (Lane B adapters)

Select the memory system with `--adapter` (default `plur`):

```bash
pnpm bm25:chunk                       # PLUR (default)
pnpm bm25:chunk --adapter mem0        # mem0 OSS, in-harness
```

| `--adapter` | Type | Enable |
|---|---|---|
| `plur` (default) | local | always |
| `mem0` | local | `pip install mem0ai` |
| `graphiti` | local | `pip install graphiti-core` + `docker compose --profile graphiti up neo4j` |
| `letta` | local (agentic) | `pip install letta` + `docker compose --profile letta up letta` |
| `langmem` | local | `pip install langmem langgraph` |
| `memobase` | local | `pip install memobase` + `docker compose --profile memobase up memobase` |
| `zep-cloud` | **hosted** | set `ZEP_API_KEY` (run flagged `locally_reproducible:false`) |
| `supermemory` | **hosted** | set `SUPERMEMORY_API_KEY` (flagged `locally_reproducible:false`) |

How it works (full design in [`docs/lane-b-adapters.md`](lane-b-adapters.md)):

- Every system implements the small `MemorySystem` interface — `ingest`,
  `search`, optional `answer`, `reset` — with **roles and timestamps as typed
  inputs** (mis-mapping them was the #1 dispute cause). Each hit carries its
  `session`, so the same scorer works for every adapter.
- **PLUR is the first adapter**; the whole harness runs through the adapter
  layer with zero score drift (proven by test + the unchanged CI golden).
- External (Python) systems run in a subprocess speaking newline-delimited
  JSON-RPC. Absent the package/service, the run fails with the subprocess's
  stderr surfaced — the same posture as a missing key.
- **Hosted adapters are disabled by default** and never required by tests/CI.
- Each adapter ships a committed `benchmark/adapters/<name>/config.yaml` (role
  map, timestamp field, search parallelism — all explicit, each cited to the
  vendor's docs), whose hash is recorded in the manifest.

> The `server.py` shims follow each vendor's documented API; confirm against the
> installed release on the first real run.

---

## 9. Reproducibility & fairness checklist

Before citing or publishing a number:

1. **Granularity is `chunk`** for any gbrain comparison.
2. **Corpus is pinned** — `config/datasets.yaml` has the sha256; `pnpm verify-corpus` exits 0.
3. **Metric axis is right** — R@K and accuracy are in separate columns, never mixed.
4. **Controls are present** for accuracy tables — `full-context` and `no-memory`.
5. **The manifest declares everything** — judge model, retrieval depth,
   adapter config hash, dataset hash. If a comparison target is declared,
   `pnpm report` confirms the protocol actually matches.
6. **Hosted runs are flagged** `locally_reproducible: false`.

---

## 10. Contributing & CI

The gate is keyless — it never downloads the real corpus or calls an external API:

```bash
pnpm typecheck     # tsc --noEmit (tsx strips types; this is what catches type bugs)
pnpm test          # unit tests (benchmark/**/*.test.ts)
pnpm ci-smoke      # fixture run → schema-valid manifest + R@5 band + report golden
```

- Tests run against committed fixtures (`corpus/fixture-longmemeval.json`) and,
  for adapters, a dependency-free **Node mock server** — no Python, no keys.
- If you intentionally change the registry or report format, regenerate the
  golden: `pnpm ci-smoke:bless`, then commit `test/golden/fixture-comparison.md`.
- A PR that breaks the manifest schema, scoring, or the report generator fails CI.

---

## 11. FAQ / pitfalls

- **"My BM25 reads 93% but gbrain says 19.8%."** You ran turn granularity; theirs
  is chunk. Use `:chunk`. (Also: gbrain's "BM25 19.8%" is mislabelled Postgres
  FTS, not real BM25.)
- **"llm_judge did nothing / errored."** No `OPENAI_API_KEY`. Use `PLUR_JUDGE=mock`
  to dry-run offline.
- **"Resume says the dir mixes protocols."** You pointed two different protocols
  at one `--checkpoint-dir`; use a fresh directory (the methodology-hash guard).
- **"The reranker is too slow."** ~3 days on CPU; use an A100 with
  `PLUR_ONNX_PROVIDER=cuda`, or `--limit` for a sample.
- **"Which number is the headline?"** None in isolation. Cite the metric, the
  granularity, and N, and let `pnpm report` render it with its comparability flag.
