# Editability harness — H12 (editability dividend) + H2b (token-volume control)

## Why this exists

The retrieval track (`per-question.ts`) measures single-query Recall@K over a
**frozen** haystack. That is the wrong instrument for the engram paper's central
claim. The paper argues for memory that is **inspectable, correctable, and
deletable** — and LongMemEval never edits anything, so it cannot show that
property has any value. On LongMemEval the embedder does ~97% of the work and the
rest of the architecture adds ~0.2pp (see the README "Significance & equivalence"
section); the engram-specific design is invisible to it by construction.

H12 is the experiment that *is* sensitive to it: **does the ability to fix a
wrong memory improve downstream task success?** A flat, append-only vector store
cannot answer "yes" — once a wrong fact is in it, it stays.

## Protocol

Each suite item plants exactly **one** wrong fact and asks a question that fact
contradicts. The same items run under several arms; success is the downstream
task outcome (`retrieve → answer → judge`). Items are **paired by id**, so the
verdict uses the same `scripts/paired_stats.py` (McNemar + Wilson + TOST) the
retrieval track uses — the harness just writes per-item checkpoints in that shape.

| Arm | Store mutation | PLUR operation it models | Expected |
|---|---|---|---|
| `frozen` | wrong fact stays, no correction | read-only / append-only memory | fail |
| `corrected` | wrong fact edited to the right value | `plur_learn` correction | pass |
| `deleted` | wrong fact removed, nothing added | `plur_forget` | fail-but-not-misled |
| `token_ctrl` | corrected store, but context filled by **non-relevance** selection at equal count | H2b: memory vs raw token volume | fail |

**Editability dividend** = `success(corrected) − success(frozen)`. The H2b
control isolates whether the gain is *memory/relevance* or merely *more context
tokens*: `token_ctrl` gets the correct fact in its store and an equal context
budget, but selects units by stride rather than relevance, so the fact is usually
not surfaced. `corrected ≫ token_ctrl` ⇒ the gain is memory, not volume.

## Authoring a suite (so the result is real, not rigged)

In each item, `gold` MUST be a substring of `correct` and MUST NOT appear in
`wrong` or any `distractor`. Then frozen genuinely lacks the answer and corrected
genuinely has it — the dividend comes from the substance, not the harness. See
`config/editability-suite.example.yaml`.

## Running

```bash
# API-free mechanics check (mock judge): proves the pipeline + the dividend.
pnpm editability:smoke
npx tsx --test benchmark/editability.test.ts

# Real verdict (needs a real judge + a larger ADVERSARIAL suite).
PLUR_JUDGE=anthropic tsx benchmark/editability.ts \
  --suite config/editability-suite.full.yaml \
  --arms frozen,corrected,deleted,token_ctrl \
  --out results/editability
pnpm stats compare results/editability/edit-frozen results/editability/edit-corrected --delta 0.05
pnpm stats compare results/editability/edit-corrected results/editability/edit-token_ctrl --delta 0.05
```

## From mechanics fixture to a publishable result

The example suite is a **mechanics** fixture: with the substring mock judge the
dividend is +100pp by construction, which proves the harness runs end to end, not
that H12 holds in the wild. The real result needs:

1. **A larger, adversarial suite (N ≥ 100).** The hard, honest version puts the
   wrong fact in the store *alongside* a correct one in the `frozen` arm too, so
   the question is whether a real model gets misled by the wrong engram when both
   are retrievable — not whether the answer is simply absent. Vary domains
   (commands, configs, people, numbers, policies) and difficulty.
2. **A real judge** (`PLUR_JUDGE=anthropic`), so "success" is a model actually
   using the corrected fact, with the LLM-judge accuracy axis (sampled → report
   mean ± SD over `--runs`, where seed variance is real, unlike retrieval R@K).
3. **The paired verdict** from `paired_stats`: McNemar p for the dividend, Wilson
   CIs per arm, and the `corrected` vs `token_ctrl` gap for H2b.

This is the experiment that moves the paper past the reviewer plateau, because it
measures the one thing retrieval recall cannot: the value of being able to change
your mind.
