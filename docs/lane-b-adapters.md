# Lane B — MemorySystem adapter design (#14)

Status: **design, approved-by-implementation**. This document specifies the
adapter layer that lets plur-bench run *external* memory systems under an
identical protocol — same corpus bytes, same scoring, same judge — for true
apples-to-apples comparison. Lane A compares PLUR against competitors' *published*
numbers; Lane B runs their code. Issues #15–#17 implement against this doc.

---

## 1. Why an adapter lane

Published numbers are protocol-confounded. The Zep↔mem0 dispute is the canonical
warning: the same system scored 58.4 / 66.0 / 75.1 / 84 on LOCOMO depending on
who ran it, and every delta traced to **adapter decisions** — speaker/role
mapping, timestamp placement (`created_at` field vs. embedded in text),
sequential vs. parallel search calls, and retrieval depth. The only defensible
comparison is **same-harness**, with each adapter's configuration committed and
justified against the vendor's documented best practice.

## 2. Prior art — supermemory/memorybench

`github.com/supermemoryai/memorybench` is the closest existing analog and the
primary reference. What we adopt and what we change:

| memorybench | plur-bench Lane B |
|---|---|
| Provider adapters (supermemory, mem0, zep) × datasets (LOCOMO, LongMemEval, ConvoMem, NoLiMa) | Same shape: adapters × {LongMemEval-S, LOCOMO} (the datasets we already load) |
| Staged pipeline: Ingest → Index → Search → Answer → Evaluate | Maps onto our `ingest` → `search` → (optional `answer`) → existing scoring/judge |
| Provider configs in code | **Committed config files** with vendor-citation requirements (stricter — see §4) |
| Mixed local/hosted, keys in env | Same, but hosted is **disabled by default** and flagged `locally_reproducible: false` (see §6) |

The key lesson: a staged pipeline with a uniform provider interface is the right
structure. Our addition is the **methodology-in-metadata** discipline from Lane A
(#7) applied to every adapter run.

## 3. The `MemorySystem` interface

A memory system, for our purposes, is something you can load a conversation into
and then query. The interface (TypeScript; the canonical home is
`benchmark/adapters/types.ts` once #15 lands):

```ts
/** One conversation session fed to a memory system. */
export interface AdapterSession {
  /** 1-based session number (maps to LMEval haystack_session_ids). */
  index: number
  /** Turns in order. role/speaker is preserved — mis-mapping it is the #1 dispute cause. */
  turns: Array<{ role: string; content: string }>
  /** ISO timestamp for the session, if the dataset provides one. Systems that
   *  support temporal reasoning must receive this in their dedicated field,
   *  NOT concatenated into the text. */
  timestamp?: string | null
}

/** A retrieved unit + its score, plus where it came from. */
export interface AdapterHit {
  /** Verbatim text of the retrieved unit (for the answer stage / context block). */
  text: string
  /** 1-based session number this unit belongs to (for canonical_doc R@K scoring). */
  session: number
  /** System-native relevance score; ordering is what matters, scale is opaque. */
  score: number
}

export interface SearchResult {
  hits: AdapterHit[]
  /** Best-effort token counters (for the cost block). */
  tokens_in?: number
  tokens_out?: number
}

/** Static description of what a system can and cannot do — drives fair scoring. */
export interface AdapterCapabilities {
  /** Accepts per-session timestamps in a dedicated field. */
  timestamps: boolean
  /** Preserves turn roles/speakers. */
  roles: boolean
  /** Runs fully locally (no network / no API key). */
  local: boolean
  /** Same input → same output (no sampling in retrieval). */
  deterministic: boolean
  /** Bundles answer generation (implements `answer`); else the harness's
   *  answer model is used for llm_judge. */
  bundledAnswer: boolean
}

export interface MemorySystem {
  readonly name: string
  /** Version string of the underlying system (recorded in the manifest). */
  readonly version: string
  readonly capabilities: AdapterCapabilities

  /** Load one question's haystack. `opts.roleMap`/`opts.timestamps` make the
   *  fairness-critical contracts explicit per call. Returns when indexed. */
  ingest(sessions: AdapterSession[], opts: IngestOptions): Promise<void>
  /** Retrieve the top-k units for a query. Parallelism is the adapter's choice
   *  but must be stated in its committed config (sequential vs parallel was a
   *  dispute axis). */
  search(query: string, k: number): Promise<SearchResult>
  /** Optional: systems that bundle generation answer here; otherwise omitted
   *  and the harness answer model is used. */
  answer?(query: string, context: string): Promise<{ answer: string; tokens_in?: number; tokens_out?: number }>
  /** Free per-question state (drop the in-memory store / reset the subprocess). */
  reset(): Promise<void>
}

export interface IngestOptions {
  /** How dataset roles map to the system's expected speaker labels. */
  roleMap: Record<string, string>
  /** Whether to pass timestamps (only if capabilities.timestamps). */
  timestamps: boolean
}
```

**Why this shape.** It is the minimal surface that (a) preserves the two
fairness-critical inputs (roles, timestamps) as first-class, typed parameters
rather than buried formatting, and (b) returns `session` per hit so our existing
`canonical_doc` R@K scoring works unchanged — exactly the trick that let LOCOMO
(#12) reuse the scorer. `answer` is optional so systems that bundle generation
(agentic ones like Letta) are scored on their own answer, while retrieval-only
systems fall through to the harness answer model.

## 4. Fairness rules

1. **Every adapter ships a committed config file** (`benchmark/adapters/<name>/config.yaml`)
   — embedder, LLM, retrieval depth, role map, timestamp handling, search
   parallelism. The file's content hash goes into `methodology.system.adapter_config`.
2. **No deviation from the vendor's documented best practice.** Each config
   value that affects results carries a comment citing the vendor doc/URL it
   came from. A setting with no citation is a review blocker.
3. **Use the system's own retrieval/answer path**, not a reimplementation. If a
   system bundles answer generation, score its answer (`answer()`), do not
   substitute ours.
4. **Capabilities gate scoring claims.** A system without `timestamps` is not
   penalized on temporal questions by withholding data we could have given —
   but neither is data injected in a way the vendor doesn't document.
5. **Determinism is recorded, not assumed.** Non-deterministic systems run with
   the same `--runs N ± SD` treatment as llm_judge.

## 5. Process boundary — TS harness ↔ Python systems

Most targets (mem0 OSS, Graphiti, Letta, LangMem, Memobase) are Python; the
harness is TypeScript. Two options were considered:

- **Port each system to TS** — rejected: infeasible (we'd reimplement their
  retrieval, defeating the point) and a fairness violation (rule §4.3).
- **Per-system subprocess with a JSON-RPC contract** — **recommended.**

**Recommendation: a newline-delimited JSON-RPC over stdio**, one subprocess per
adapter, spoken by a thin Python shim the adapter ships
(`benchmark/adapters/<name>/server.py`). The TS side
(`benchmark/adapters/subprocess.ts`, #16) spawns `python server.py`, writes one
JSON request per line, reads one JSON response per line:

```
→ {"method":"ingest","params":{"sessions":[...],"opts":{...}}}
← {"ok":true}
→ {"method":"search","params":{"query":"...","k":30}}
← {"ok":true,"result":{"hits":[{"text":"...","session":3,"score":0.81}],"tokens_in":1200}}
→ {"method":"reset"}
← {"ok":true}
```

Rationale: process isolation (each system's heavy deps stay in its own venv),
language-agnostic (a non-Python system speaks the same contract), crash-isolated
(a subprocess hang fails one adapter, not the harness), and trivially mockable
(tests speak the contract to a fake server — no real system needed, keeping CI
keyless and dependency-free). The contract is versioned in the design doc and
asserted by a conformance test every adapter must pass.

## 6. API-key / hosted policy

- Hosted systems (**Zep Cloud**, **Supermemory engine**) get adapter code +
  committed config, but are **disabled by default**. They activate only when
  the relevant env key (`ZEP_API_KEY`, `SUPERMEMORY_API_KEY`) is present;
  absent → the adapter exits with a clear message (same pattern as `llm_judge`
  without `OPENAI_API_KEY`).
- **No test or CI path requires any API key.** Adapter logic is covered by a
  mock subprocess; conformance tests run offline.
- Hosted runs set `methodology.comparability` / manifest flag
  **`locally_reproducible: false`** so the report visibly distinguishes them
  from results anyone can rerun.

## 7. Cost / effort estimate (drives Lane B priority)

| Adapter | Lang | Infra | Effort | Notes |
|---|---|---|---|---|
| **PLUR** (#15) | TS | none | S | wraps existing vendored core; zero-drift gate is the real work |
| **mem0 OSS** (#16) | Py | none | M | `mem0.Memory` local; pin embedder/LLM; avoid the hosted-client repro trap (mem0ai/mem0#2800, #3944) |
| **Graphiti** (#17) | Py | **Neo4j** (docker) | L | Zep's OSS core; needs a graph DB service; closest proxy to Zep's numbers |
| **Letta** (#17) | Py | Letta server (docker) | L | agentic; bundles `answer` (SimpleQA-style grading documented) |
| **LangMem** (#17) | Py | none | M | no first-party benchmark; lower priority |
| **Memobase** (#17) | Py | Memobase server | M | publishes LOCOMO category numbers |
| **Zep Cloud** (#17) | hosted | key | S | adapter + config, disabled; `locally_reproducible: false` |
| **Supermemory** (#17) | hosted | key | S | adapter + config, disabled |

Priority (fixed by the epic): mem0 OSS → Graphiti → Letta → LangMem/Memobase,
hosted prepared-but-disabled throughout.

## 8. Done means (epic #19)

PLUR, mem0 OSS, Graphiti, and Letta produce same-harness LongMemEval-S results
(both scoring tiers) with committed adapter configs, rendered by the Lane A
report generator with full methodology metadata — every row reproducible from
the manifest, hosted rows flagged.
