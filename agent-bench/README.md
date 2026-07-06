# agent-bench — does PLUR memory improve agent outcomes?

The retrieval track (`benchmark/`) measures whether the right evidence is
*retrieved*. agent-bench measures the next question: does having that memory
change **task outcomes**? It runs the same prompt **with** vs **without** PLUR
memory and scores both.

Ported from `datacore-bench` (the original agent-task A/B harness behind the
engram paper's H2a/H3 directional results) and **reframed** so it is
reproducible by anyone:

- The original A/B was with/without the whole **Datacore** system, measured
  against the operator's live personal engram store. Nobody else can reproduce
  that. Here the single variable is **PLUR memory**, and each scenario carries
  its own **synthetic `seed_engrams`** — so the run depends on no private store.

## How it works

For each scenario:

| Arm | What it gets |
|---|---|
| `memory` | `claude --print` with an MCP config naming only the PLUR server, pointed at an isolated store seeded with the scenario's `seed_engrams`, + a `plur_session_start` nudge |
| `baseline` | `claude --print --mcp-config <empty> --strict-mcp-config` from an isolated dir — no memory |

Seed engrams are **not** pasted into either prompt (that would hand the baseline
the answer). Scoring is deterministic (`contains` / `not_contains` / `regex`,
offline) plus a comparative LLM judge that does not know which arm had memory.
`winner ∈ {memory, baseline, tie}`; report ties honestly (a `cold` control
should tie — memory shouldn't help on general-knowledge tasks).

## Run

```bash
pip install -r requirements.txt          # PyYAML

python run.py --list
python run.py --mock --deterministic-only               # offline mechanics demo (no claude/PLUR/API)
python run.py --mock --deterministic-only --full-context # + token-economics mechanic
python tests/test_harness.py                            # smoke test (offline)

# real run (needs `claude` + a PLUR MCP command; cross-tier via --model):
python run.py --category convention
python run.py --model claude-haiku-4-5-20251001 --full-context
```

## Two questions, three arms

Each scenario runs up to three arms on the **same** task prompt:

| Arm | Gets | Answers |
|---|---|---|
| `memory` | PLUR seeded with the scenario's engrams | — |
| `baseline` | nothing | **Does memory beat no-memory?** (`winner`) — H2a |
| `full_context` | the raw `full_context_source` dumped into the window | **Does memory reach the same answer far cheaper?** — token economics, #42 |

Every arm now records `usage` (input / output / context tokens) and a `$cost`
(from `lib/pricing.py`; unknown models cost `None`, never a silent `$0`). When a
scenario carries a `full_context_source`, `--full-context` runs that arm and the
report gives, per scenario, the **context reduction** of `memory` vs
`full_context` and whether it held **at matched answer quality** — plus a median
across the suite. The `--full-context` arm only runs for scenarios that actually
carry a source (otherwise there is no honest baseline to save against).

> **On the "context reduction %".** Under `--mock` this figure is synthetic (a
> char-count estimate that demonstrates the pipeline). The paper-grade number
> comes from a real `PlurClaudeRunner` run, where `usage` is the model's reported
> token count. It is a saving **versus full-context injection**, not versus
> parametric/weights (weights use zero retrieval tokens — a different baseline).
> The internal "~69%" cost-model figure is a projection, **not** this measurement.

## Scenario format

```yaml
name: deploy-command
category: convention          # cold | convention | preference | discoverability | continuation
description: ...
prompt: "What command deploys this service to production?"
seed_engrams:                 # the memory the `memory` arm is given (SYNTHETIC only)
  - "The production deploy command for this service is `make release`."
full_context_source: |        # OPTIONAL: the raw doc a memoryless agent would be
  # Onboarding (excerpt)       # handed to brute-force the task. Enables the
  ...                          # token-economics arm. MUST contain the gold
  The deploy command is `make release`.   # string(s) the scoring checks, so the
  ...                          # full_context arm reaches matched quality.
scoring:
  - {type: deterministic, check: contains, value: "make release", weight: 1.0}
  - {type: llm-judge, criterion: "...", scale: "1-5", weight: 0.7}
```

**Authoring rule (public repo):** keep `seed_engrams` and scoring **synthetic**.
Never put real conventions, preferences, server info, or other personal data in
a published scenario — that is exactly what stayed behind in the retired
(private) datacore-bench. Make `gold` (the deterministic `value`) appear only in
the `seed_engrams`, so the `memory` arm genuinely separates from `baseline`.

## Status

The `MockRunner` path (offline) is unit-tested and proves the harness mechanics.
The real win-rate is produced with `PlurClaudeRunner` on a box that has `claude`
+ PLUR installed — like the retrieval track's definitive runs. The seeding wiring
(`PLUR_HOME` + MCP config) is best-effort and may need a tweak to match the
installed PLUR version. Report the **full denominator including ties**, a
clustered re-analysis (contests share tiers/scenarios), and the LLM-judge
adjudicator + an inter-rater check before quoting any win-count.
