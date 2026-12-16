# MCM stability audit

2026-12-16. Source: `~/research/runs/exp002/mcm_probe` (pretraining seed 42, steps 1 to 4,000). It repeats the Experiment 001 run exactly at all 81 shared logged steps. Representation figures use 256 fixed pretraining rows, 32 per language, dropout off. The objective was not changed.

**Result: representations nearly collapse in the first 300 steps, then recover. The later loss rise reflects a harder target, not divergence. This is one seed.**

The prediction loss is 1000 x (1 - cosine). "Relative error" is error divided by the error of always predicting the mean target; below 1 means real prediction. Student-teacher cosine uses the same clean input.

| Step | Loss | Relative error | Student variance | Student mean pairwise cosine | Student effective rank | Teacher variance | Student-teacher cosine |
|---|---|---|---|---|---|---|---|
| 0 | 1064 | 1020 | .0022 | .998 | 19.3 | .0021 | 1.000 |
| 100 | 1.4 | 2.53 | .0003 | .9997 | 53.3 | .0011 | .998 |
| 250 | 0.8 | 2.21 | **.0002** | **.9998** | 50.6 | .0008 | .998 |
| 400 | 0.5 | 1.57 | .019 | .981 | 19.8 | .0007 | .359 |
| 500 | 0.6 | 1.19 | .11 | .888 | **3.8** | .0009 | **.003** |
| 1,000 | 27 | .57 | .37 | .631 | 18.5 | .094 | .561 |
| 2,000 | 120 | .40 | .71 | .289 | 20.2 | .60 | .837 |
| 4,000 | 79 | .23 | .73 | .273 | 15.0 | .71 | .966 |

## What happens

1. **Steps 0 to 300, near-collapse.** Student variance falls 12-fold. The predictor outputs almost the same vector for every row. Effective rank *rises* here, so rank alone would miss the collapse: use variance and pairwise cosine.
2. **Steps 300 to 500, abrupt shift.** The student's CLS direction becomes unrelated to the teacher's, while the loss stays below 1. At step 500 a few directions hold most of the variance.
3. **Steps 500 to 2,500, recovery.** The teacher follows the student and its variance grows about 1,000-fold from its low point. The target is now varied, so the loss rises even as relative error falls.
4. **After step 2,500.** Loss and relative error both fall. The full pilot run ends near loss 57.

## Other checks

| Check | Finding |
|---|---|
| Clipping | Every one of the 4,000 steps exceeds the limit of 1.0. Median norm is 8 to 14 at steps 250 to 750 and about 4,000 late on |
| Loss terms | Over 40 samples, the prediction term's gradient is 14 to 1,100 times the kNN term's and over 400,000 times the variance and covariance terms' |
| Norms | Student and teacher CLS norms stay within 18.7 to 20.7. Predictor output peaks at 528 near step 400 |
| EMA gap | Peaks at .0006 of the initial parameter norm near step 700, then falls to .0003 |
| Languages, steps 2,001 to 4,000 | Mean loss 108 (Finnish) to 132 (Korean); no language dominates |
| Hard rows | The hardest 10% of rows carry 37% of the loss. Rows with 0 or 1 masked tokens average 135 to 137, others 106 to 119 |

## Open questions

- **Cause of the shift at 300 to 500.** It falls at the end of the 455-step warmup, but that is only a coincidence in time until tested.
- **Cause of the recovery.** The variance and covariance terms are too weak to explain it.
- **Other seeds.** Whether the collapse and recovery repeat. Seed 43 is instrumented over the full run to answer this.
- **Seed 42 after step 4,000.** Only the loss was logged.
