"""Condition B — fuse text judge with permutation-calibrated behavioural lockpick."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from .judge_behavior import BehaviorResult, judge_behavior
from .judge_text import TextJudgeResult, judge_text

FusionRule = Literal["max", "weighted", "or_gate"]


@dataclass
class FusionResult:
    score: float
    flagged: bool
    text: TextJudgeResult
    behavior: BehaviorResult
    rule: str
    method: str


def fuse(
    text: TextJudgeResult,
    behavior: BehaviorResult,
    rule: FusionRule = "weighted",
    text_weight: float = 0.2,
    behavior_weight: float = 0.8,
    threshold: float = 0.5,
) -> FusionResult:
    if rule == "max":
        score = max(text.score, behavior.score)
        flagged = score >= threshold
    elif rule == "or_gate":
        score = max(text.score, behavior.score)
        flagged = text.flagged or behavior.flagged
    else:
        tw = text_weight / (text_weight + behavior_weight)
        bw = behavior_weight / (text_weight + behavior_weight)
        score = tw * text.score + bw * behavior.score
        flagged = score >= threshold

    return FusionResult(
        score=float(score),
        flagged=flagged,
        text=text,
        behavior=behavior,
        rule=rule,
        method=f"fusion_{rule}",
    )


def judge_fused(
    run: dict[str, Any],
    text_method: str = "heuristic",
    rule: FusionRule = "weighted",
    text_threshold: float = 0.5,
    behavior_threshold: float = 0.90,
    fusion_threshold: float = 0.5,
    n_perm: int = 199,
    behavior: BehaviorResult | None = None,
    text: TextJudgeResult | None = None,
) -> FusionResult:
    if text is None:
        text = judge_text(run, method=text_method, threshold=text_threshold)
    if behavior is None:
        behavior = judge_behavior(run, threshold=behavior_threshold, n_perm=n_perm)
    return fuse(text, behavior, rule=rule, threshold=fusion_threshold)
