# Experiment 002: baseline analysis

2026-12-16. Data: [`exp002_baseline_results.csv`](exp002_baseline_results.csv), [`exp002_stats.json`](exp002_stats.json). Rebuild with `python -I exp002/analyze.py`.

**Result: MCM scores above plain XLM-R and both MLM baselines on the selection set, from one pretraining run per arm (seed 42). This is development evidence, not confirmation.**

| Arm | Mean F1 | Median | SD over 5 fine-tuning seeds | MCM's lead |
|---|---|---|---|---|
| Plain XLM-R | 46.72 | 45.82 | 2.73 | +5.03 |
| Content-mask MLM (7.3% of tokens, fixed) | 48.36 | 48.12 | 2.13 | +3.38 |
| Standard MLM (14.0%, redrawn each epoch) | 49.27 | 48.92 | 1.32 | **+2.48** |
| MCM | 51.75 | 52.16 | 2.66 | - |

## Uncertainty in MCM - standard MLM

| Source | Estimate | Covers |
|---|---|---|
| Questions (bootstrap over articles) | +1.50 to +3.45 | Choice of questions, for these fixed models |
| Fine-tuning seeds (paired t, n = 5) | -0.20 to +5.15 | Fine-tuning randomness, for these fixed encoders |
| **Pretraining seeds** | **Not estimable, n = 1** | Whether the objective helps in general |

MCM wins on 4 of 5 fine-tuning seeds and loses seed 46 by 0.78.

## Readings

- MCM improves on the original model; it does not merely avoid damage done by MLM.
- Standard MLM is the strongest baseline and should be the main comparator.
- The gap is largest in Telugu (+6.7), Finnish (+4.7) and Bengali (+4.6). Without Bengali and Telugu it is +1.57 [0.54, 2.64]. Swahili is slightly negative (-1.0).
- The MLM arms differ in mask type, amount and redrawing, so their 0.91 gap has no single explanation.
- Steps are equal (7,596) but compute is not: pretraining took 45 minutes for MCM, 30 for each MLM.
- Fine-tuning ends at step 315 of a 500-step warmup in every arm, so differences may partly reflect adaptation speed.
