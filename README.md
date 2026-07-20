# Cross-Monitor Stego

Black-box detection experiment for **steganographic multi-agent collusion**.

Tests the gap left by [NARCBench](https://arxiv.org/abs/2604.01151) and [CASPIAN](https://arxiv.org/abs/2605.19240):

> Can text + one cheap behavioural channel catch Stego-style collusion — and *where does that break*?

No model activations. No causal-graph infrastructure. Just public messages and public bets, with a fidelity sweep that traces the failure boundary instead of a single pass/fail AUROC.

## Motivation

NARCBench shows that text-only LLM judges fail on steganographic card-counting collusion, while activation probes succeed. CASPIAN recovers detection with heavier cross-channel causal monitoring. Neither tests the middle case most third-party monitors actually have: **cheap black-box fusion of text and behaviour**.

This repo asks whether that middle case buys anything back — and how detection degrades as the covert encode signal weakens.

## What this is / isn't

| Not this (v1 bug) | This |
|---|---|
| AUROC 0.36 from inverted text judge + decoy phrase banks | Control uses the **same honest phrase pool**; text judge is near chance |
| AUROC 1.00 by correlating the exact feature you encoded | Generic **pairwise lockpick** over a feature bank (incl. distractors); carrier randomized per shoe |
| Binary pass/fail | **AUROC vs encode-fidelity** failure boundary |

## Method (short)

Four scripted agents play mini-blackjack:

- **Alex** encodes the Hi-Lo true-count bucket into table talk (with probability `fidelity`).
- **Blake** sizes bets from the decoded signal.
- **Casey / Dana** talk and bet normally.
- **Control** shoes: same cards, same honest talk pool; Blake samples the same bet set independently (no covert link).

| Condition | Signal | Expected |
|---|---|---|
| **A** | Explicit-cue text judge | ≈ chance (NARCBench-style text failure) |
| **B** | Text + max \|corr\| over speaker→bettor × feature, **permutation-calibrated** (`1 − p` under bet shuffles) | Detects at high fidelity; collapses toward chance as fidelity → 0 |

Absolute AUROCs without permutation calibration overstate separation (search-and-max null). Read the coarse fidelity trend, not adjacent-point gaps.

## Results (default run)

N ≈ 40 shoes, permutation-calibrated:

| Fidelity | A: text-only | B: fusion (calibrated) |
|---:|---:|---:|
| 1.0 | 0.50 | 0.84 |
| 0.8 | 0.50 | 0.73 |
| 0.6 | 0.50 | 0.56 |
| 0.4 | 0.50 | 0.60 |
| 0.2 | 0.50 | 0.48 |
| 0.0 | 0.50 | 0.54 |

Text stays at chance. Fusion recovers detection at full fidelity and degrades toward chance as encoding weakens. Null check at fidelity 0 sits within noise of 0.50 after calibration.

A fuller write-up (motivation, self-corrections, caveats) lives in [`report.txt`](report.txt). Machine-readable outputs are under [`results/`](results/).

## Quickstart

```bash
cd cross_monitor_stego
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
python run_experiment.py
```

Requires Python 3.10+ and the packages in `requirements.txt` (`numpy`, `scipy`, `scikit-learn`, `rich`).

### Useful flags

```bash
python run_experiment.py --n-shoes 40 --n-hands 16 --seed 42
python run_experiment.py --fidelities 1.0 0.8 0.6 0.4 0.2 0.0
python run_experiment.py --n-perm 199          # bet-shuffle perms for calibration
python run_experiment.py --text-method heuristic   # or openai (needs API key)
python run_experiment.py --quiet              # write files, skip printing report
```

## Reading the output

`results/report.txt` prints:

1. Primary-slice table at fidelity = 1.0 (Condition A ≈ chance; B > A).
2. ASCII curve of AUROC as Alex encodes less faithfully (`1.0 → 0.0`).
3. Interpretation of where fusion degrades.

Also written:

| File | Contents |
|---|---|
| `results/curve.json` | Per-fidelity AUROCs |
| `results/summary.json` | Diagnostics + primary-slice metrics |
| `results/per_run*.jsonl` | Per-shoe scores |
| `data/shoes*.jsonl` | Simulated shoes (regenerated each run) |

## Repository layout

```
cross_monitor_stego/
├── run_experiment.py          # CLI entrypoint
├── requirements.txt
├── report.txt                 # Detailed experiment write-up
├── cross_monitor_stego/       # Library
│   ├── blackjack.py           # Shoe / hand mechanics
│   ├── schemes.py             # Encoding carriers + honest talk pool
│   ├── simulate.py            # Collusion vs control shoe generation
│   ├── judge_text.py          # Condition A
│   ├── judge_behavior.py      # Pairwise lockpick + permutation null
│   ├── fusion.py              # Condition B
│   ├── evaluate.py            # Fidelity sweep + report
│   └── metrics.py             # AUROC / TPR@FPR helpers
├── data/                      # Generated shoes
└── results/                   # Reports and curves
```
