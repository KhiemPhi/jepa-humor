# Phase 3 protocol: independent pretraining replication

**Status: the seed 43 part is fixed, written 2026-12-16 before any seed 43 result. The confirmatory part is a DRAFT and needs approval. `confirm.jsonl` has not been scored by any model.**

This replaces the corpus change proposed in `exp001/REPLICATION_PLAN.md`. The frozen Experiment 001 corpus is unchanged, so seed 42 does not need rerunning and stays comparable.

## Fixed: seed 43

| Arm | Variant | Differs from the seed 42 run in |
|---|---|---|
| MCM | `mcm` | Pretraining seed only (monitoring is read-only) |
| Standard MLM, mask redrawn each epoch | `mlm15dyn` | Pretraining seed only |
| Content-mask MLM | `mlm` | Pretraining seed only |

- Pretraining seed controls data order, dropout, MLM corruption, random masks and the new predictor's starting weights. The content-word mask is stored in the rows and is the same for all seeds.
- Fine-tuning seeds 42 to 46, scored on `selection.jsonl`.
- Plain XLM-R has no pretraining seed and is not rerun.
- **Every seed is reported,** including collapsed or poor ones. A crash for hardware reasons is rerun with the same seed and noted.

### Near-collapse and recovery, defined in advance

Measured on the fixed 256 probe rows, dropout off.

| Term | Rule | Seed 42 |
|---|---|---|
| **Near-collapse** | At some step up to 1,000, student CLS variance is below 25% of its step 0 value **and** mean pairwise cosine is above .999 | Yes (8%, .9998, step 250) |
| **Recovery** | At the last probe, student and teacher variance are both above 10 times the step 0 value **and** relative error is below .5 | Met at step 4,000; later steps not measured |

## Added 2026-12-17: seeds 44 and 45

Authorized after the seed 43 result was read, and written before either seed was started. Same three arms, settings, fine-tuning seeds, reporting rules and collapse definitions as seed 43. Both are reported whatever they show. The confirmation set stays unscored.

The BEIR downloads (91 files, not used here) were deleted to free disk. Until they are restored, `audit/freeze_manifest.py --verify` reports them missing. `exp001/freeze.py --verify` is unaffected.

## Draft: confirmatory analysis

**Set.** `confirm.jsonl`, 2,673 questions from 2,363 articles in 8 languages. Built by `build_confirm.py`; counts and hash in `frozen/confirm_report.json`.

- No question, article or passage is shared with the pretraining, fine-tuning or selection files. Near-duplicates and likely translations of their questions, and of TyDiQA dev questions, were removed.
- **It is not a random sample.** The corpus builder skipped these questions because no passage sentence met its rules (shares a word with the question, at least 5 words, limited masking). Question words found in the passage: 15%, against 31% in the selection set. Expect lower scores.
- It has no English, and only 60 Bengali, 69 Swahili and 92 Indonesian questions.
- The translation filter misses some true translations.
- Same source and style as TyDiQA dev, on which MCM's EMA was tuned.

**Proposed analysis**

1. Unit: the pretraining seed. Each seed gives one gap, averaged over five fine-tuning seeds.
2. Primary comparison: MCM - standard MLM. Secondary: MCM - content-mask MLM.
3. Primary metric: mean F1 over the 8 languages. Secondary: F1 over all questions pooled, because three languages are small.
4. Primary seeds: 43, 44, 45. Seed 42 prompted the hypothesis, so it is reported separately.
5. Supported if all three gaps are positive and the mean is at least +0.9. Not supported if the mean is zero or below. Otherwise inconclusive.
6. Statistically significant only if the 95% t interval over pretraining seeds excludes zero.
7. Scored once, after all seeds are trained. Fine-tuned models are not kept, so this repeats the fine-tuning (about 2.5 minutes each).

**Decisions needed before it is final:** three or five seeds; whether languages with under 100 questions stay in the primary mean.

## Reporting uncertainty

Always three separate figures, never pooled:

| Source | How | What it does not cover |
|---|---|---|
| Pretraining seed | t interval over per-seed gaps, with n. Not computed for n = 1; for n = 2, show both values | - |
| Fine-tuning seed | SD and paired t interval within one pretraining seed | Pretraining variance |
| Questions | Bootstrap over articles within language | Any training variance |

## Controls for a separate GPU

| Variant | Teacher sees |
|---|---|
| `mcm_rand` | Random whole words hidden: same number of tokens per row as the content mask where whole words allow, never the content-mask words |
| `mcm_nomask` | The clean row |

Same seeds, rows, order and objective as `mcm`. `mcm` - `mcm_rand` tests word choice; `mcm` - `mcm_nomask` tests masking at all. Launch on another machine with `bash exp003/run.sh start controls 43`. See `README.md`.
