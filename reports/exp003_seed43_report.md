# Experiment 003: pretraining seed 43

2026-12-17. Rules fixed beforehand in [`exp003/PROTOCOL.md`](../exp003/PROTOCOL.md). Numbers: [`exp003_results.json`](exp003_results.json), rebuilt with `python -I exp003/analyze.py`. Run from commit `c19a4e2`.

**Result: MCM leads standard MLM again, by 2.14 F1 (seed 42: 2.48). Much of the lead comes from Bengali and Telugu. These are selection-set results from two pretraining seeds, not confirmation.**

## Scores (mean F1 over 9 languages, 2,475 selection questions)

| Arm | Pretraining seed 42 | Pretraining seed 43 |
|---|---|---|
| MCM | 51.75 | 50.83 |
| Standard 15% MLM | 49.27 | 48.70 |
| Content-mask MLM | 48.36 | 48.74 |
| Plain XLM-R (no pretraining seed) | 46.72 | same |

Seed 43 by fine-tuning seed:

| Arm | 42 | 43 | 44 | 45 | 46 | SD |
|---|---|---|---|---|---|---|
| MCM | 50.65 | 52.33 | 53.23 | 48.55 | 49.41 | 1.95 |
| Standard MLM | 47.41 | 51.77 | 48.55 | 47.21 | 48.54 | 1.83 |
| Content-mask MLM | 47.83 | 52.01 | 48.98 | 47.84 | 47.06 | 1.95 |

## MCM's lead, with each uncertainty kept separate

**1. Pretraining seeds (the evidence that counts for the objective).** No interval is given for n = 2.

| Comparison | Seed 42 | Seed 43 | Mean |
|---|---|---|---|
| **MCM - standard MLM** | +2.48 | +2.14 | +2.31 |
| MCM - content-mask MLM | +3.38 | +2.09 | +2.74 |
| MCM - plain XLM-R | +5.03 | +4.11 | +4.57 |

**2. Within seed 43 only.** These intervals do not cover pretraining variance.

| Comparison | Fine-tuning seeds won | Fine-tuning seeds, 95% t | Questions, 95% bootstrap |
|---|---|---|---|
| MCM - standard MLM | 5 of 5 | -0.05 to +4.32 | +1.09 to +3.19 |
| MCM - content-mask MLM | 5 of 5 | +0.10 to +4.08 | +1.16 to +3.02 |
| MCM - plain XLM-R | 5 of 5 | +1.90 to +6.33 | +3.02 to +5.19 |

## Languages: MCM - standard MLM

| Seed | ar | bn | en | fi | id | ko | ru | sw | te | Mean without bn, te |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 | +2.0 | +4.6 | +1.6 | +4.7 | +1.6 | +1.5 | +0.6 | -1.0 | +6.7 | +1.57 |
| 43 | +1.5 | +8.4 | +1.0 | +0.8 | -1.5 | +4.9 | -1.5 | -0.9 | +6.5 | **+0.62** |

Telugu and Bengali gain in both seeds. Swahili is slightly negative in both. Indonesian and Russian change sign. A claim of a broad multilingual gain is not supported yet.

## Near-collapse and recovery

**Seed 43 meets both pre-set rules: it nearly collapsed and it recovered.**

| Step | Loss | Relative error | Student variance | Mean pairwise cosine | Effective rank | Teacher variance | Student-teacher cosine | EMA gap |
|---|---|---|---|---|---|---|---|---|
| 0 | 962 | 923 | .0022 | .9978 | 19.3 | .0021 | 1.000 | 0 |
| 250 | 0.9 | 1.94 | **.0002** | **.9998** | 50.7 | .0009 | .998 | .00014 |
| 500 | 0.7 | 1.05 | .076 | .924 | 6.0 | .0014 | .109 | .00054 |
| 1,000 | 12 | .82 | .33 | .673 | 12.8 | .029 | .768 | .00055 |
| 2,000 | 43 | .32 | .53 | .469 | 14.1 | .27 | .941 | .00045 |
| 4,000 | 44 | .19 | .48 | .524 | 14.9 | .46 | .964 | .00029 |
| 7,500 | 35 | .14 | .57 | .432 | **7.3** | .49 | .993 | .00006 |

- **Same timing in both seeds.** Lowest variance is at step 250 (10% of the start; seed 42: 8%). Student-teacher cosine then falls to about zero near step 600 (-.04 at step 575; seed 42: -.02 at 600).
- **Different path afterwards.** At step 4,000 seed 43's student variance is .48 against .73, and its loss 44 against 79.
- **Effective rank falls late,** from 14.9 at step 4,000 to 7.3 at 7,500. One direction holds 67% of the variance at the end. Seed 42 was not measured after step 4,000, so this may or may not be typical.
- **Clipping:** all 7,596 steps exceeded the limit of 1.0, as in seed 42's first 4,000.
- Recovery in two seeds does not show that it always happens, or that the near-collapse affects the final score.

## Other observations

- The two MLM arms are tied in seed 43 (48.70 and 48.74). Seed 42's 0.91 advantage for standard MLM did not repeat.
- The gains exist on top of unequal compute: 46 minutes of pretraining for MCM, 27 to 28 for each MLM.
- MCM and content-mask MLM saw identical batches and masks (same checksum).

## Integrity

- All predictions were rescored and match. Corpus, code and library hashes were verified at launch.
- The objective was not changed. No run was discarded or restarted.
- The confirmation set still matches its frozen hash, and the Phase 3 launcher has no way to score it. No locked-test result file exists.

## What is still untested

1. Whether the lead holds over more pretraining seeds and on the confirmation set.
2. Whether selective masking matters. The random-mask and no-mask teacher controls are built and smoke-tested but have not been run.
