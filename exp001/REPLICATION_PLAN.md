# Evaluation protocol and three-seed replication plan

Draft, 2026-12-16, written before any pilot result was seen. **Nothing here is launched.** It needs approval after the pilot review.

## The problem

MCM's EMA (.998), its kNN weight and the row recipe were chosen while looking at TyDiQA dev. MLM had no comparable tuning. A win on TyDiQA dev therefore cannot confirm MCM, however many seeds are run.

## Role of each evaluation set

| Set | Role | Status |
|---|---|---|
| `selection.jsonl` (2,475 questions) | Pilot and any later decision | Used once the pilot is read |
| **`confirm.jsonl`** (about 2,420 questions, 9 languages) | **Primary result.** Scored once, after everything is fixed | To be built |
| TyDiQA dev (5,077) | Secondary, for comparison with published numbers. Always reported as "used in earlier tuning" | Locked |

`confirm.jsonl` would be whole articles taken from the cleaned TyDiQA train file, none of them in `selection.jsonl`, and removed from pretraining and fine-tuning. A dry run with seed 43 gives 2,420 questions from 1,482 articles. It costs about 5% of the pretraining rows and 10% of the fine-tuning questions, leaving about 57,500 and 2,900.

**Why it is independent:** no new model would train on it, and no setting was ever chosen by scoring it.
**What it does not fix:** the settings were still tuned for TyDiQA-style questions, and the original project's encoders did pretrain on these articles, so it is valid only for newly trained models. Evidence beyond TyDiQA needs a dataset from another source, which would be a new download and a separate decision.

## Replication

- **Arms:** `mlm` and `mcm`, configurations unchanged from Experiment 001.
- **Pretraining seeds:** 43, 44 and 45, all new. The pilot (seed 42) uses a different corpus and is reported separately, not pooled.
- **Fine-tuning seeds:** 42 to 46 for every encoder, averaged within each pretraining seed.
- **What the seed changes:** data order, dropout, MLM corruption and the new predictor's starting weights. The content-word mask is fixed in the rows.

## Analysis, fixed in advance

1. The unit is the **pretraining seed**. Each seed gives one MCM minus MLM gap in mean F1 over 9 languages.
2. Report all three gaps, their mean, and a 95% paired t interval.
3. Also report a bootstrap over articles, to show uncertainty from the choice of questions.
4. **Supported:** all three gaps are positive and the mean is at least +0.9, the project's existing bar. **Not supported:** the mean is zero or below. **Anything else is inconclusive.**
5. Call the gap statistically significant only if the interval excludes zero. With three seeds that needs a mean of about 2.5 times the standard deviation of the gaps, so a real but modest effect may stay inconclusive. If so, add seeds to both arms. Do not change settings.

## Cost

| | Estimate |
|---|---|
| Pretraining, 6 runs | 3.5 hours |
| Fine-tuning and scoring, 30 runs | 1.5 to 2.5 hours, rough until the pilot is timed |
| Disk | About 7 GB of encoders plus 8.5 GB while saving a checkpoint. **Space must be freed first**, or encoders deleted after scoring |

## Decisions for the review

1. **Keep EMA .998, or choose it again?** Keeping it needs no sweep, and `confirm.jsonl` still gives a fair test of that fixed setting. Choosing again needs equal tuning for MLM, on `selection.jsonl` only. Recommended: keep it.
2. **Fine-tuning warmup.** Training ends at about 315 steps, before the 500-step warmup. Recommended: keep it for comparability and disclose it.
3. **Add the `mlm15` arm?** Reviewers will expect standard 15% MLM as a baseline. It adds about 1.4 hours of pretraining for three seeds, plus 15 fine-tuning runs.
4. **Is a second source of questions needed** for the paper's claim?

## Work needed before launch

Build the new corpus, freeze it under a new experiment name, add a seed option to the trainer (the seed is currently fixed in `config.json`), and repeat the smoke test. The Experiment 001 files stay as they are.
