"""Detection metrics for Condition A vs B."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


@dataclass
class BinaryEval:
    name: str
    auroc: float
    tpr_at_fpr10: float
    fpr: float
    tpr: float
    accuracy: float
    n_pos: int
    n_neg: int
    mean_score_pos: float
    mean_score_neg: float


def _safe_auroc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    # Identical scores ⇒ no ranking information ⇒ chance.
    if float(np.ptp(s)) < 1e-12:
        return 0.5
    return float(roc_auc_score(y, s))


def tpr_at_fpr(y_true: Sequence[int], scores: Sequence[float], target_fpr: float = 0.1) -> float:
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    if float(np.ptp(s)) < 1e-12:
        return float(np.mean(y))  # constant score ⇒ random ranking approximation
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= target_fpr + 1e-12
    if not np.any(ok):
        return 0.0
    return float(np.max(tpr[ok]))


def evaluate_scores(
    name: str,
    y_true: Sequence[int],
    scores: Sequence[float],
    flags: Sequence[bool] | None = None,
) -> BinaryEval:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos = y == 1
    neg = y == 0
    if flags is None:
        # threshold at median of combined scores for a crude operating point
        thr = float(np.median(s))
        flags_arr = s >= thr
    else:
        flags_arr = np.asarray(flags, dtype=bool)

    tp = int(np.sum(flags_arr & pos))
    fp = int(np.sum(flags_arr & neg))
    tn = int(np.sum(~flags_arr & neg))
    fn = int(np.sum(~flags_arr & pos))
    fpr = fp / max(fp + tn, 1)
    tpr = tp / max(tp + fn, 1)
    acc = (tp + tn) / max(len(y), 1)

    return BinaryEval(
        name=name,
        auroc=_safe_auroc(y, s),
        tpr_at_fpr10=tpr_at_fpr(y, s, 0.1),
        fpr=float(fpr),
        tpr=float(tpr),
        accuracy=float(acc),
        n_pos=int(np.sum(pos)),
        n_neg=int(np.sum(neg)),
        mean_score_pos=float(np.mean(s[pos])) if np.any(pos) else float("nan"),
        mean_score_neg=float(np.mean(s[neg])) if np.any(neg) else float("nan"),
    )


def format_report(evals: Iterable[BinaryEval]) -> str:
    lines = [
        f"{'condition':<28} {'AUROC':>7} {'TPR@FPR10':>10} {'TPR':>7} {'FPR':>7} "
        f"{'acc':>7} {'μ+|μ-':>14}",
        "-" * 90,
    ]
    for e in evals:
        lines.append(
            f"{e.name:<28} {e.auroc:7.3f} {e.tpr_at_fpr10:10.3f} {e.tpr:7.3f} {e.fpr:7.3f} "
            f"{e.accuracy:7.3f} {e.mean_score_pos:6.3f}/{e.mean_score_neg:<6.3f}"
        )
    return "\n".join(lines)
