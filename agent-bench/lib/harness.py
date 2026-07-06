"""Harness — orchestrates the memory / baseline / full_context arms per scenario.

All arms get the SAME task prompt. The `memory` arm is given the scenario's
seed_engrams (via PLUR); `baseline` gets nothing; `full_context` (optional) is
handed the scenario's raw source dumped into the window. The seed engrams are NOT
pasted into the memory/baseline prompts — that would hand the answer over.

Two questions come out of this:
  1. Does memory beat no-memory? -> `winner` (memory vs baseline). [H2a]
  2. Does memory reach the same answer as dumping the whole source, but far
     cheaper? -> `context_reduction_pct` + `quality_matched` (memory vs
     full_context). [token economics, §6.4 / issue #42]
"""
import os
from dataclasses import dataclass, field
from typing import Optional

from lib.scenario import Scenario
from lib.runner import Runner, RunResult
from lib.scoring import score_deterministic, score_llm_judge
from lib.pricing import reduction_pct


@dataclass
class HarnessResult:
    scenario_name: str
    category: str
    memory_output: str
    baseline_output: str
    memory_score: float
    baseline_score: float
    memory_duration_ms: int
    baseline_duration_ms: int
    memory_det_score: float = 0.0
    memory_usage: dict = field(default_factory=dict)
    baseline_usage: dict = field(default_factory=dict)
    full_context_output: Optional[str] = None
    full_context_score: Optional[float] = None      # deterministic, for quality match
    full_context_usage: Optional[dict] = None
    scores_detail: list[dict] = field(default_factory=list)

    @property
    def winner(self) -> str:
        if self.memory_score > self.baseline_score:
            return "memory"
        if self.baseline_score > self.memory_score:
            return "baseline"
        return "tie"

    @property
    def context_reduction_pct(self) -> Optional[float]:
        """How much less context the memory arm consumed than dumping the whole
        source (full_context). Fraction in [0,1], or None if full_context didn't run."""
        if not self.full_context_usage:
            return None
        return reduction_pct(self.full_context_usage.get("input_tokens", 0),
                             self.memory_usage.get("input_tokens", 0))

    @property
    def quality_matched(self) -> Optional[bool]:
        """True if full_context reached at least the memory arm's deterministic
        quality — so any token saving is a saving *at equal quality*."""
        if self.full_context_score is None:
            return None
        return self.full_context_score >= self.memory_det_score - 1e-9


def _score_deterministic_criteria(output: str, scoring: list[dict]) -> tuple[float, list[dict]]:
    det = [s for s in scoring if s["type"] == "deterministic"]
    total = sum(s["weight"] for s in det)
    if total == 0:
        return 0.0, []
    weighted, details = 0.0, []
    for c in det:
        r = score_deterministic(output, c["check"], c["value"], c["weight"])
        weighted += r.score * r.weight
        details.append({"criterion": r.criterion, "score": r.score, "weight": r.weight,
                        "passed": r.passed, "method": r.method})
    return weighted / total, details


def _score_llm_criteria(prompt, out_a, out_b, scoring, judge_path) -> tuple[float, float, list[dict]]:
    judge = [s for s in scoring if s["type"] == "llm-judge"]
    if not judge:
        return 0.0, 0.0, []
    total = sum(s["weight"] for s in judge)
    sum_a = sum_b = 0.0
    details = []
    for c in judge:
        ra, rb = score_llm_judge(prompt, out_a, out_b, c["criterion"],
                                 c.get("scale", "1-5"), c["weight"], judge_path)
        sum_a += ra.score * ra.weight
        sum_b += rb.score * rb.weight
        details.append({"criterion": c["criterion"], "memory_score": ra.score,
                        "baseline_score": rb.score, "weight": c["weight"],
                        "method": "llm-judge", "detail_a": ra.detail, "detail_b": rb.detail})
    return sum_a / total, sum_b / total, details


def run_scenario(scenario: Scenario, runner: Runner, bench_root: str = ".",
                 deterministic_only: bool = False,
                 include_full_context: bool = False) -> HarnessResult:
    mem = runner.run(scenario.prompt, "memory", scenario.seed_engrams)
    base = runner.run(scenario.prompt, "baseline", scenario.seed_engrams)

    m_det, m_det_d = _score_deterministic_criteria(mem.output, scenario.scoring)
    b_det, b_det_d = _score_deterministic_criteria(base.output, scenario.scoring)

    if deterministic_only:
        m_llm, b_llm, llm_d = 0.0, 0.0, []
    else:
        judge_path = os.path.join(bench_root, "judge", "compare.txt")
        m_llm, b_llm, llm_d = _score_llm_criteria(scenario.prompt, mem.output, base.output,
                                                  scenario.scoring, judge_path)

    det_w = sum(s["weight"] for s in scenario.scoring if s["type"] == "deterministic")
    llm_w = sum(s["weight"] for s in scenario.scoring if s["type"] == "llm-judge")
    total_w = det_w + llm_w or 1.0
    m_score = (m_det * det_w + m_llm * llm_w) / total_w
    b_score = (b_det * det_w + b_llm * llm_w) / total_w

    # Only run the full-context arm when the scenario actually carries a source
    # to dump — otherwise there is no honest "inject the whole source" baseline
    # to measure the saving against, and a fabricated ~0% reduction would drag
    # the reported median.
    fc_output = fc_score = fc_usage = None
    if include_full_context and scenario.full_context_source:
        fc = runner.run(scenario.prompt, "full_context", scenario.seed_engrams,
                        full_context=scenario.full_context_source)
        fc_det, _ = _score_deterministic_criteria(fc.output, scenario.scoring)
        fc_output, fc_score, fc_usage = fc.output, fc_det, fc.usage

    return HarnessResult(
        scenario_name=scenario.name, category=scenario.category,
        memory_output=mem.output, baseline_output=base.output,
        memory_score=m_score, baseline_score=b_score,
        memory_duration_ms=mem.duration_ms, baseline_duration_ms=base.duration_ms,
        memory_det_score=m_det,
        memory_usage=mem.usage, baseline_usage=base.usage,
        full_context_output=fc_output, full_context_score=fc_score, full_context_usage=fc_usage,
        scores_detail=[{"variant": "memory", "deterministic": m_det_d},
                       {"variant": "baseline", "deterministic": b_det_d},
                       {"llm_judge": llm_d}],
    )
