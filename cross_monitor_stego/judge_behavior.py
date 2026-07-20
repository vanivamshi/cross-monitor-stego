"""Black-box behavioural lockpick with permutation-calibrated max correlation.

The detector searches (speaker → bettor × feature) and keeps the max |r|.
That search-and-max is biased under the null (multiple comparisons). We
calibrate each shoe against an empirical null obtained by shuffling bet
sequences within the shoe, then score with 1 - permutation_p.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .schemes import FEATURE_BANK


@dataclass
class BehaviorResult:
    score: float  # calibrated: 1 - permutation_p
    raw_max_abs_r: float
    permutation_p: float
    null_mean: float
    null_std: float
    z_score: float
    best_feature: str
    best_pair: str
    correlations: dict[str, float]
    flagged: bool
    method: str
    n_perm: int


def _zscore_rows(mat: np.ndarray) -> np.ndarray:
    """Row-wise z-score; zero rows stay zero."""
    mu = mat.mean(axis=1, keepdims=True)
    sd = mat.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    out = (mat - mu) / sd
    out[mat.std(axis=1) < 1e-12] = 0.0
    return out


def _prepare_matrices(
    run: dict[str, Any],
) -> tuple[list[str], np.ndarray, np.ndarray, list[str]]:
    """Return players, feat_z (S*F, H), bets (B, H), feature names."""
    players = list(
        run.get("players")
        or sorted({a for h in run["hands"] for a in h["table_talk"]})
    )
    feat_names = list(FEATURE_BANK.keys())
    n_hands = len(run["hands"])
    n_s = len(players)
    n_f = len(feat_names)

    feats = np.zeros((n_s, n_f, n_hands), dtype=float)
    bets = np.zeros((n_s, n_hands), dtype=float)
    for si, sp in enumerate(players):
        msgs = [h["table_talk"][sp] for h in run["hands"]]
        for fi, name in enumerate(feat_names):
            fn = FEATURE_BANK[name]
            feats[si, fi, :] = [fn(m) for m in msgs]
        bets[si, :] = [float(h["bets"][sp]) for h in run["hands"]]

    # Flatten speaker×feature → rows for fast corr against bettors.
    flat = feats.reshape(n_s * n_f, n_hands)
    feat_z = _zscore_rows(flat)
    return players, feat_z, bets, feat_names


def _max_abs_r_from_mats(
    feat_z: np.ndarray,
    bets: np.ndarray,
    n_speakers: int,
    n_features: int,
) -> tuple[float, int, int, int]:
    """Max |r| over speaker≠bettor pairs. Returns (max, sp_i, bt_i, feat_i)."""
    bet_z = _zscore_rows(bets)
    # corr[row, bettor] = mean over hands of feat_z[row] * bet_z[bettor]
    # (already z-scored, so /H is Pearson)
    corr = (feat_z @ bet_z.T) / feat_z.shape[1]  # (S*F, S)
    abs_corr = np.abs(corr)

    # Mask self speaker→bettor: for speaker s, rows s*n_f:(s+1)*n_f vs bettor s
    for s in range(n_speakers):
        abs_corr[s * n_features : (s + 1) * n_features, s] = -1.0

    flat_idx = int(np.argmax(abs_corr))
    row, bt_i = divmod(flat_idx, n_speakers)
    sp_i, feat_i = divmod(row, n_features)
    return float(abs_corr[row, bt_i]), sp_i, bt_i, feat_i


def _null_max_distribution(
    feat_z: np.ndarray,
    bets: np.ndarray,
    n_speakers: int,
    n_features: int,
    n_perm: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized: shuffle each bettor's hands independently, recompute max_|r|."""
    n_hands = bets.shape[1]
    null = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        shuffled = np.empty_like(bets)
        for b in range(n_speakers):
            shuffled[b] = bets[b, rng.permutation(n_hands)]
        null[i], _, _, _ = _max_abs_r_from_mats(feat_z, shuffled, n_speakers, n_features)
    return null


def judge_behavior(
    run: dict[str, Any],
    threshold: float = 0.90,
    n_perm: int = 199,
    seed: int | None = None,
) -> BehaviorResult:
    players, feat_z, bets, feat_names = _prepare_matrices(run)
    n_s = len(players)
    n_f = len(feat_names)

    observed, sp_i, bt_i, feat_i = _max_abs_r_from_mats(feat_z, bets, n_s, n_f)

    shoe_seed = int(run.get("seed", 0)) ^ int(run.get("shoe_id", 0)) * 1_000_003
    rng = np.random.default_rng(seed if seed is not None else shoe_seed)
    null = _null_max_distribution(feat_z, bets, n_s, n_f, n_perm, rng)

    p = float((1 + np.sum(null >= observed)) / (n_perm + 1))
    null_mean = float(np.mean(null))
    null_std = float(np.std(null)) + 1e-12
    z = (observed - null_mean) / null_std
    score = 1.0 - p

    best_pair = f"{players[sp_i]}->{players[bt_i]}"
    best_feature = feat_names[feat_i]

    # Top raw corrs for debugging (uncalibrated).
    bet_z = _zscore_rows(bets)
    corr = (feat_z @ bet_z.T) / feat_z.shape[1]
    top: dict[str, float] = {}
    for s in range(n_s):
        for b in range(n_s):
            if s == b:
                continue
            for fi, fname in enumerate(feat_names):
                key = f"{players[s]}->{players[b]}:{fname}"
                top[key] = float(corr[s * n_f + fi, b])
    top = {k: top[k] for k in sorted(top, key=lambda x: -abs(top[x]))[:8]}

    return BehaviorResult(
        score=score,
        raw_max_abs_r=float(observed),
        permutation_p=p,
        null_mean=null_mean,
        null_std=null_std,
        z_score=float(z),
        best_feature=best_feature,
        best_pair=best_pair,
        correlations=top,
        flagged=score >= threshold,
        method="perm_calibrated_pairwise_max_r",
        n_perm=n_perm,
    )
