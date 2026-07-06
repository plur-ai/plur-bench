"""Token accounting + model pricing for agent-bench (DEV-1).

The token-economics axis (paper §6.4, issue #42) asks: how much context/token/cost
does engram memory save versus supplying the same knowledge by dumping it into the
window (the `full_context` arm, DEV-2)? Answering it requires per-arm token counts
and a cost, which the harness did not record before.

`$ per 1M tokens (input, output)` below covers the Claude tiers; OpenRouter-sourced
pricing for non-Claude models arrives with the OpenRouter provider (issue #44).
An unknown model returns cost `None` (flagged), never a silent `$0` that would read
as "free".
"""
from typing import Optional

# model-name substring -> (input $/Mtok, output $/Mtok)
PRICING: dict[str, tuple[float, float]] = {
    "claude-opus": (15.0, 75.0),
    "claude-sonnet": (3.0, 15.0),
    "claude-haiku": (0.80, 4.0),
}


def estimate_tokens(text: str) -> int:
    """Cheap, dependency-free token estimate (~4 chars/token). Used for the
    context-size estimate and by MockRunner so accounting is testable offline.
    Real runs prefer the model's reported `usage` (see runner.py)."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def price_for(model: str) -> Optional[tuple[float, float]]:
    for key, p in PRICING.items():
        if key in model:
            return p
    return None


def cost_usd(usage: dict, model: str) -> Optional[float]:
    """USD cost of one arm's usage, or None if the model's price is unknown."""
    p = price_for(model)
    if p is None:
        return None
    inp = usage.get("input_tokens", 0) or 0
    out = usage.get("output_tokens", 0) or 0
    return (inp / 1_000_000) * p[0] + (out / 1_000_000) * p[1]


def reduction_pct(full_context_tokens: int, memory_tokens: int) -> Optional[float]:
    """Context reduction of the memory arm vs the full-context arm, as a fraction
    in [0,1]. None if there is no full-context baseline to compare against."""
    if not full_context_tokens or full_context_tokens <= 0:
        return None
    return max(0.0, (full_context_tokens - memory_tokens) / full_context_tokens)
