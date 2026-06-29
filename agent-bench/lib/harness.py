"""Harness — orchestrates the with/without-PLUR A/B for one scenario.

Both arms get the SAME prompt. The with-memory arm is additionally given the
scenario's seed_engrams (via PLUR); the baseline arm gets nothing. The seed
engrams are NOT pasted into either prompt — injecting them would hand the
baseline the answer and destroy the comparison. Scoring is identical to
datacore-bench (deterministic per-output + comparative LLM-judge).
"""
import os
from dataclasses import dataclass, field
from typing import Optional

from lib.scenario import Scenario
from lib.runner import Runner, RunResult
from lib.scoring import score_deterministic, score_llm_judge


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
    scores_detail: list[dict] = field(default_factory=list)

    @property
    def winner(self) -> str:
        if self.memory_score > self.baseline_score:
            return "memory"
        if self.baseline_score > self.memory_score:
            return "baseline"
        return "tie"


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
                 deterministic_only: bool = False) -> HarnessResult:
    mem = runner.run(scenario.prompt, with_memory=True, seed_engrams=scenario.seed_engrams)
    base = runner.run(scenario.prompt, with_memory=False, seed_engrams=scenario.seed_engrams)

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

    return HarnessResult(
        scenario_name=scenario.name, category=scenario.category,
        memory_output=mem.output, baseline_output=base.output,
        memory_score=m_score, baseline_score=b_score,
        memory_duration_ms=mem.duration_ms, baseline_duration_ms=base.duration_ms,
        scores_detail=[{"variant": "memory", "deterministic": m_det_d},
                       {"variant": "baseline", "deterministic": b_det_d},
                       {"llm_judge": llm_d}],
    )
