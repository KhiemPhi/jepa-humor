# ACL Day 1 summary

Second version, 2026-12-16, against `Current_best` at `e0ae6f6`. Details: [configuration audit](CONFIGURATION_AUDIT.md) (A items), [contamination audit](DATA_CONTAMINATION_AUDIT.md) (B items), [config matrix](MATCHED_CONFIG.csv), [dataset sources](DATASET_SOURCES.md), [Experiment 001](../exp001/README.md).

## Verdict

**Much improved, but not yet ready for the masking-direction runs or the headline claims.** The released recipes show that every mask vs random pair is properly matched. What remains is about evidence, not bookkeeping:

1. **One pretraining run per arm.** No reported gap has pretraining variance behind it (A3).
2. **MCM was tuned per task on reported data; MLM was not** (A18, B4).
3. **Direction cannot be isolated.** The code has no option where the student is masked and the loss is on CLS (A4).
4. **The margin over the best baseline is small outside retrieval and PAWS-X.** It is +0.21 on MLQA and +0.67 on TyDiQA.
5. **The original row files and per-seed scores are still missing** (A2).

The matched MLM vs MCM comparison can start now as [Experiment 001](../exp001/README.md).

## What I got wrong in the first version

- `cog_keep` is 1.0, not 0.8, so A7 and most of A8 are withdrawn.
- TyDiQA fine-tuning uses English rows only, so it does not see the train/dev overlap (B6).
- TyDiQA pretraining rows do not use the gold answer (B7).
- My first TyDiQA rebuild had about half the rows. It has been replaced.

## Corrective actions, in order

**Before claiming anything**
1. Copy from the original machine: `/tmp/tudao/jcls_tasks/task_cog/`, `task_pairs/`, the per-seed results, logs, row builders and `gpu_gate`. `/tmp` may be wiped. (A2)
2. Run at least 3 pretraining seeds per arm, and treat the pretraining seed as the unit of analysis. (A3)
3. Choose EMA and kNN weight on data that is never reported, with equal tuning effort for the baselines. (A18, B4)

**For the masking-direction study**

4. Add a student-masked CLS option so direction can be crossed with loss position. Until then only `jtok` default vs `--jtok_dir cmm` is a clean contrast. (A4)
5. Match masked tokens between the TyDiQA arms, which differ by 19%. (A5)
6. Compare test H with the same-rows gap of +0.50, not +1.34. (A8)

**For the paper**

7. Redo HYPERPARTISAN and ACL-ARC on de-duplicated test sets, or drop them. (B1)
8. Re-select GLUE, AdvGLUE, TAPT, BEIR and section 14 XQuAD results on validation only. (B2, B3, B9)
9. Fix the shallow checkpoint copy and the EMA epoch offset, then decide which runs to repeat. (A9, A11)
10. Use the cleaned row files and the new XNLI probes. (B5, B6, B15)
