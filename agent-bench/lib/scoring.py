"""Scoring engine — deterministic checks and LLM-as-judge.

Ported from datacore-bench unchanged except for neutral wording (the judge must
not know which arm had memory). Deterministic scoring is offline and needs no
API key; the LLM judge shells out to the `claude` CLI (inherits Claude Code
auth) and is skipped under --deterministic-only.
"""
import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class ScoreResult:
    criterion: str
    score: float       # 0.0-1.0
    weight: float
    passed: bool
    method: str        # "deterministic" or "llm-judge"
    detail: Optional[str] = None


def score_deterministic(output: str, check: str, value: str, weight: float) -> ScoreResult:
    if check == "contains":
        passed = value in output
    elif check == "not_contains":
        passed = value not in output
    elif check == "regex":
        passed = bool(re.search(value, output))
    else:
        return ScoreResult(f"{check}: {value}", 0.0, weight, False, "deterministic",
                           detail=f"Unknown check type: {check}")
    return ScoreResult(f"{check}: {value}", 1.0 if passed else 0.0, weight, passed, "deterministic")


def score_llm_judge(
    prompt: str, output_a: str, output_b: str, criterion: str, scale: str, weight: float,
    judge_prompt_path: str, repetitions: int = 3, model: str = "claude-sonnet-4-6",
) -> tuple[ScoreResult, ScoreResult]:
    """LLM-as-judge comparison. Returns (score_a, score_b). Runs `repetitions`
    times with randomized A/B order so position bias cancels."""
    import os, random, json, subprocess, tempfile

    with open(judge_prompt_path) as f:
        template = f.read()
    max_score = int(scale.split("-")[1]) if "-" in scale else 5
    scores_a: list[float] = []
    scores_b: list[float] = []
    judge_dir = os.path.join(tempfile.gettempdir(), "plur-agent-bench-judge")
    os.makedirs(judge_dir, exist_ok=True)

    for _ in range(repetitions):
        if random.random() < 0.5:
            filled = template.format(prompt=prompt, criterion=criterion, scale=scale,
                                     output_a=output_a, output_b=output_b)
            order = "ab"
        else:
            filled = template.format(prompt=prompt, criterion=criterion, scale=scale,
                                     output_a=output_b, output_b=output_a)
            order = "ba"
        try:
            proc = subprocess.run(["claude", "--print", "--model", model, filled],
                                  capture_output=True, text=True, timeout=60, cwd=judge_dir)
            text = proc.stdout
        except (subprocess.TimeoutExpired, FileNotFoundError):
            continue
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            m = re.search(r'\{[^{}]*"score_a"[^{}]*\}', text)
            if not m:
                continue
            try:
                parsed = json.loads(m.group())
            except (json.JSONDecodeError, ValueError):
                continue
        try:
            sa, sb = parsed["score_a"], parsed["score_b"]
        except KeyError:
            continue
        if order == "ab":
            scores_a.append(sa / max_score); scores_b.append(sb / max_score)
        else:
            scores_a.append(sb / max_score); scores_b.append(sa / max_score)

    avg_a = sum(scores_a) / len(scores_a) if scores_a else 0.0
    avg_b = sum(scores_b) / len(scores_b) if scores_b else 0.0
    agreement = (len(set(1 if a > b else 0 for a, b in zip(scores_a, scores_b))) == 1) if scores_a else False
    return (
        ScoreResult(criterion, avg_a, weight, avg_a > 0.5, "llm-judge",
                    detail=f"avg={avg_a:.2f} over {len(scores_a)} reps, agreement={agreement}"),
        ScoreResult(criterion, avg_b, weight, avg_b > 0.5, "llm-judge",
                    detail=f"avg={avg_b:.2f} over {len(scores_b)} reps, agreement={agreement}"),
    )
