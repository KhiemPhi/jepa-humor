# Configuration audit (Mission A)

Second version, 2026-12-16, audited against `Current_best` at `e0ae6f6`. The first version used `8bea48d`, before the recipes were released. Arm-by-arm matrix: [`MATCHED_CONFIG.csv`](MATCHED_CONFIG.csv). No training was launched and no tracked file was edited.

**Verified** = checked in code or recipes here. **Documented** = stated by the project, not checkable here.

Short paths: `pretrain_x.py` = `experiment/master_xlm/sinoxenic/pretrain_x.py`; `XT/` = `experiment/jcls_tasks/xtreme/`; `WHY` = `XT/why/WHY_EXPERIMENTS.md`; `REPORT` = `REPORT_glue_beir_rankify.md`. Other `.py` files are in `src/jepa_humor/`.

## What changed since the first version

| Finding | Status now |
|---|---|
| A1. MCM code does not run | **Fixed** for the argument error. `experiment/master_xlm/sinoxenic/src/jepa_humor/jepa.py` accepts every argument the trainer passes. `gpu_gate` is still missing |
| A2. Recipes, scripts and logs missing | **Partly fixed.** Recipes, `ft_mlqa.py` and `xtreme_ft.py` are in. Row files, row builders, per-seed scores and logs are not |
| A5. Arms mask different amounts | **Narrowed.** True for TyDiQA, not for MLQA |
| A7. Test G will crash | **Withdrawn. I was wrong.** I inferred `cog_keep` 0.8; the recipe says 1.0 |
| A8. Test H random probe hides about 25% more | **Withdrawn** for the same reason. The wrong hard-coded gap stands |

## Critical

**A3. One pretraining run per arm (verified).** Every released recipe uses seed 42. The five seeds are fine-tuning seeds, so no reported gap has a pretraining variance behind it.

**A4. Mask direction is confounded with loss position (verified).** In `pretrain_x.py:424-441`:

| Path | Student sees | Teacher sees | Loss on |
|---|---|---|---|
| `jcls` (MCM) | clean | masked | CLS |
| `jtok` default | masked | clean | masked tokens |
| `jtok --jtok_dir cmm` | clean | masked | masked tokens |
| `mlm` | 80/10/10 corrupted | none | masked tokens, vocabulary |

There is still no student-masked CLS option, so MCM vs the token or MLM arms changes two things at once. The only clean direction contrast available is `jtok` default vs `cmm`.

## Major

**A2. What is still missing.** The row files (`task_cog/*`, `task_pairs/*`, `xtreme_x2en`), their builders, `run_X1.py`, `SUMMARY.md`, `diag/report_audit.py`, per-seed JSONs and logs. `REPORT` section 16.2 says every cell was recomputed from those JSONs, which cannot be repeated here.

**A5. TyDiQA arms mask different amounts (verified in the recipes).** Content-word mask .0733, random mask .0614 of tokens: 19% more. MLQA is nearly equal (.0739 vs .0728).

**A6. The section 14 gain does not replicate across language subsets (documented).** Cognate minus random over the seven subsets in `REPORT:621-629`: -0.32, -0.15, -0.06, +0.28, +0.41, -0.44, +1.97. Without the all-three run the mean is -0.05.

**A8. Test H compares against the wrong gap (verified).** `XT/why/h_parse.py` hard-codes +1.34 at EMA .998, from a random arm trained on other rows (`qovS`). The same-rows gap is +0.50 (`WHY:33,146`).

**A10. MCM vs MLM changes more than the objective (verified).**
- MLM resumes a pretrained head; MCM starts a random predictor (`pretrain_x.py:342-345`).
- "MLM random" masks 14% of tokens, while the MCM arms on TyDiQA and MLQA mask 6 to 7%.
- On PAWS-X, PAN-X, UD-POS and Tatoeba, MCM also uses separate sentence views and turns dropout off; MLM uses concatenated pairs with dropout.
- UD-POS gives MLM 32,358 steps and MCM 21,572.

**A18. MCM settings were tuned per task, MLM settings were not (documented, `REPORT` section 16.2).** EMA ranges over .998 to .99995 and kNN weight over .01 to 600. The report itself says this favours MCM.

**A19. The XNLI token comparison is not matched (verified).** `j_xn_cls` and `x_xn_mask` also differ in `target_avg_layers` (0 vs 8), so the pair does not isolate CLS vs token targets.

**A9. EMA schedule in `train_ssl.py` is off by one epoch (verified).** Runs of 1 or 2 epochs use .9999 from the first step; that is 34 of the 48 `configs/pretrain_*.yml`. The XTREME arms are unaffected, because all use a constant EMA.

**A11. `finetune.py` reloads the wrong weights at the end (verified).** `finetune.py:905,918` keep a shallow `state_dict().copy()`. The XTREME scripts are unaffected: `xtreme_ft.py` copies properly for classification and tagging, and the QA tasks use the final model.

**A12. Some arms mix two encoders (documented).** Section 14 MLM-random seeds 45 and 46 (`REPORT:602`), and XNLI MLM with the XE mask, seeds 45 and 46 (`mlm report.md`).

## Minor

- **A13.** Masks are fixed across epochs (`pretrain_x.py:275`). Same in both arms.
- **A14.** The GLUE configs vary learning rate and epochs by task and do not reproduce one published row as committed.
- **A15.** `save_best_model_on: test` appears in 20 configs, but no code reads it.
- **A20.** The TyDiQA mask recipe predates many flags, so those values come from today's defaults. They are listed per arm in `matched_baselines.json`.

## Good news

- **A16. Every mask vs random pair is matched (verified).** For TyDiQA, MLQA, XQuAD, PAWS-X and PAN-X, the recipes differ only in the mask or the mask row file. Steps are equal.
- **A21. The XTREME fine-tuning scripts do not select on test (verified).** QA tasks use the final model; the others select on English dev.

## Cannot be verified here

Per-seed scores; whether the released `jepa.py` is the exact version used for each arm; GPU and library versions; anything about the PAWS-X, PAN-X, XNLI, UD-POS and Tatoeba row files.
