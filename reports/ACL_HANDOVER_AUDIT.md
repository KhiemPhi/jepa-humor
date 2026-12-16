# ACL handover audit

> **Update, same day.** This is a snapshot from about 22:00 UTC. Since then the baseline report, stability audit and registry were completed, and Phase 3 was authorized. A confirmation set turned out to be possible **without changing the training corpus**, so the corpus rebuild in sections E to G is no longer needed. See `exp003/`.

2026-12-16, about 22:00 UTC. Repo at `487f69a`, level with `origin/main`. No training was launched, no frozen file was changed, and the locked test was not scored.

Labels: **Verified** = recomputed or re-hashed here today. **Documented** = written in the repo, artifacts not here. **Unsupported** = no source found in any branch or on this disk.

## A. Executive summary

**This is the original VM, not a fresh one.** It has been up since 2026-12-15 19:27 UTC, and Experiments 001 and 002 ran here on its L4. Nothing has to be transferred to continue the TyDiQA work. The files that are missing come from an older machine (`/home/tudao`, `/tmp/tudao`).

| State | Items |
|---|---|
| **Complete** | Data audit and freeze; plain XLM-R; content-mask MLM; MCM; **standard dynamic 15% MLM (49.27, finished 18:26, not committed)**; instrumented MCM run to step 4,000 (finished 18:50) |
| **Running** | Nothing. GPU idle, no training process |
| **Not started** | Pretraining seeds beyond 42; `confirm.jsonl`; `reports/exp002_baseline_analysis.md`; `reports/mcm_stability_audit.md` |
| **Blocked** | PAWS-X, PAN-X, XNLI, UD-POS and retrieval work: row files are missing. Full replication: 11 GB of disk free |
| **At risk** | All trained weights exist only on this disk |

**Main result (verified).** MCM leads standard MLM by **2.48 F1**, not the 3.38 measured against the weaker content-mask MLM. This is one pretraining seed per arm, so it is not yet evidence that the objective is better.

### Phase status

| Phase | Item | Status |
|---|---|---|
| 0 | Provenance and overlap audit | Done. Translated duplicates between pretraining rows and `selection.jsonl` were not checked |
| 0 | Frozen manifest | Done. **867 of 867 files match** (52.3 GB, re-hashed today) |
| 0 | Matched configurations | Done for Experiment 001; its manifest verifies. 5 of 14 historical comparisons are not matched |
| 0 | Registry | **Stale.** Lists standard MLM and the probe run as incomplete |
| 0 | Evaluation protocol, EMA tuning disclosure | Done (`EVALUATION_PROTOCOL.md`) |
| 0 | Independent confirmation set | **Not built.** Designed only, about 2,420 questions |
| 0 | Persistent preservation | **Not done.** Local archives only; they exclude weights and all of Experiment 002 |
| 1 | Four arms x 5 fine-tuning seeds | Done |
| 1 | Per-language comparison | Computed today, below. Committed files cover only three arms |
| 1 | Final baseline report | **Missing** |
| 2 | Instrumented run | Done; it repeats the pilot exactly (81 of 81 shared logged steps, same loss, gradient norm and batches) |
| 2 | Stability analysis | First pass in section D. Formal report **missing** |
| 3 | Pretraining seeds 2 and 3 | **None launched here.** Other servers cannot be seen from this machine |

### Work since `c287dc2`

One commit, `487f69a`: the `exp002/` scripts, replication plan, evaluation protocol, registry and three-arm results. The standard MLM and probe results came later and are on disk only. The working tree was clean before this report.

At 21:30 an earlier session deleted `runs/exp002/mcm_probe/ckpt.pt` (4.5 GB) to free space. That run cannot be resumed; its logs and three snapshots remain.

## B. Experiment registry

### On this server (all verified)

Shared by every row: TyDiQA corpus `exp001` (60,771 pretraining rows, 3,220 English fine-tuning questions, 2,475 selection questions), `xlm-roberta-base` revision `e73636d4`, fine-tuning seeds 42 to 46, `exp001/config.json`. Paths are under `~/research/runs/`.

| ID | Objective | Pretrain seed | Git commit | Status | Mean F1 (median) | Location |
|---|---|---|---|---|---|---|
| EXP002-A | None (plain XLM-R) | none | `c287dc2` + exp002 | Complete | 46.72 (45.82) | `exp002/base` |
| EXP001-MLM | MLM, fixed content-word mask, 7.3% of tokens | 42 | `c287dc2` | Complete | 48.36 (48.12) | `exp001/mlm` |
| EXP002-B | MLM, 15% redrawn each epoch, 14.0% of tokens | 42 | `c287dc2` + exp002 | Complete | **49.27 (48.92)** | `exp002/mlm15dyn` |
| EXP001-MCM | MCM, CLS target, EMA .998, same fixed mask as EXP001-MLM | 42 | `c287dc2` | Complete | **51.75 (52.16)** | `exp001/mcm` |
| EXP002-D | MCM, instrumented, steps 1 to 4,000 | 42 | `c287dc2` + exp002 | Diagnostic | Not fine-tuned | `exp002/mcm_probe` |

`c287dc2` + exp002 means the scripts ran before they were committed in `487f69a`.

| Arm | s42 | s43 | s44 | s45 | s46 |
|---|---|---|---|---|---|
| Plain XLM-R | 44.92 | 50.99 | 47.69 | 44.17 | 45.82 |
| Content-mask MLM | 48.12 | 51.77 | 48.74 | 46.58 | 46.59 |
| Standard MLM | 48.19 | 51.59 | 48.93 | 48.92 | 48.70 |
| MCM | 52.16 | 54.68 | 53.52 | 50.45 | 47.92 |

Encoder SHA-256, re-hashed today (the first two match the pilot's record):

- `exp001/mcm`: `773ccb4106c33b98525190ccc6407c52c3e9d138f37d64f268fbd8c2d3caa83c`
- `exp001/mlm`: `cb2586cf1f7be51309ce28f52ba2385841360e5ba62a21d85829cfb6184277fb`
- `exp002/mlm15dyn`: `88bf91042f38fbcdff0f72622b065baf3d6203039c2b6c79b335640b1888ec61` (not in the committed registry)

### Historical runs (documented only)

All used pretraining seed 42 on the `/home/tudao` machine. Only `pretrain.json` recipes are here, under `experiment/jcls_tasks/xtreme/results/`. Scores are medians over fine-tuning seeds 42 to 46, from `REPORT_glue_beir_rankify.md` section 16.1, except Tatoeba, which is a single zero-shot score. The run commits are unknown.

| Task | Random-mask MCM | Task-mask MCM | Best MLM arm | Recipes |
|---|---|---|---|---|
| PAWS-X | `xt_pwRE3_te` 85.48 | `xt_pwOE3_te` 86.78 | 85.51 (15%, 2x steps) | `xt_mlm_pw15`, `xt_mlm_pwO` |
| TyDiQA | `xt_qarx_tyC4m8_te` 54.55 | `xt_qa_tyC4m8_te` 55.05 | 53.42 (task mask) | `xt_mlm_tyR15`, `xt_mlm_tyC4` |
| MLQA | `xt_qarx_cpo998_te` 66.72 | `xt_qa_cpo998_te` 67.74 | 66.81 (15%, 2x steps) | `xt_mlm_cpoR15`, `xt_mlm_cpo_mq` |
| XQuAD | `xt_qarx_cpo_te` 74.93 | `xt_qa_cpo_te` 75.62 | 74.53 (15%, 2x steps) | same as MLQA |
| PAN-X | `xt_pxKR95_te` 59.19 | `xt_pxK95_te` 60.87 | 60.62 (15%, 2x steps) | `xt_mlm_px15`, `xt_mlm_pxK` |
| XNLI | none | `j_xn_cls` 74.19 | 75.12 (task mask, 3 seeds) | `xt_mlm_xn15` |
| UD-POS | 72.74 | No mask: `xt_xvCk600e4E5_te` 73.35 | 72.52 (2x steps) | `xt_mlm_udR15e6` |
| Tatoeba | 77.57 | No mask: 78.86 (180k rows) | 72.25 (2x steps) | `xt_mlm_x2enR15` |

The GLUE, SuperGLUE, AdvGLUE, TAPT, BEIR and Rankify results in `final/` belong to earlier projects and were not re-audited.

## C. Missing artifact inventory

### Needed from another VM for the TyDiQA replication: nothing

Corpus, XLM-R weights, code and the Python environment are all here and verify.

### Needed from `/tmp/tudao` and `/home/tudao` for the mechanism claims

`/tmp` may already be wiped. Paths come from the recipes and scripts. **Sizes are estimates** from row counts or comparable files here; nobody has listed that machine.

| Priority | Path | Est. size | Needed for |
|---|---|---|---|
| 1 | `/tmp/tudao/jcls_tasks/task_pairs/{pawsx,pawsx_O,pawsx_R}/pairs.jsonl` | 0.1-0.2 GB each | PAWS-X |
| 1 | `/tmp/tudao/jcls_tasks/task_cog/{panx_E,panx_K,panx_KR}/xtreme_cog.jsonl` | 0.1-0.2 GB each | PAN-X |
| 1 | `/tmp/tudao/jcls_tasks/ck_xtreme/{xt_pwOE3_te,xt_pxK95_te,xt_pxKR95_te}/encoder/` | 1.1 GB each | Transplants and entity reliance without retraining |
| 1 | `/home/tudao/jepa-humor/experiment/jcls_tasks/xtreme/`: `SUMMARY.md`, `run_X1.py`, `diag/`, `logs/`, `results/<arm>/<task>_s42..46.json`, `why/res/`, and any layer-swap or word-swap scripts | under 0.1 GB | Checking every documented number |
| 2 | `/tmp/tudao/jcls_tasks/task_cog/tydiqa_qovC/xtreme_cog.jsonl` | 0.06 GB | Testing the rebuilt TyDiQA rows |
| 2 | `/tmp/tudao/jcls_tasks/task_cog/mlqa_pairs_dense_1way/xtreme_cog.jsonl` | 0.12 GB | Testing the rebuilt MLQA rows |
| 2 | `/tmp/tudao/jcls_tasks/ck_xtreme/{xt_qa_tyC4m8_te,xt_qa_cpo998_te,xt_qarx_cpo998_te}/encoder/`, `/tmp/tudao/jcls_tasks/ck_why/ty_rand/encoder/` | 1.1 GB each | Mask vs random probes |
| 2 | `/tmp/tudao/jcls_tasks/xtreme_x2en/xtreme_cog.jsonl` (about 664,500 rows) | 0.3-0.6 GB | Retrieval |
| 2 | `/tmp/tudao/jcls_tasks/ck_xtreme/xt_xv_ema9999_knn150/encoder/` | 1.1 GB | Retrieval |
| 3 | `/tmp/tudao/jcls_tasks/task_pairs/xnli/pairs.jsonl`, `task_cog/udpos_S/xtreme_cog.jsonl`, `task_cog/tydiqa_qovS/xtreme_cog.jsonl` | 0.05-0.2 GB each | Secondary tasks |

**Already deleted at source, per the report:** encoders for `xt_pwRE3_te` (the PAWS-X random-mask control), `xt_mlm_pw15`, `xt_mlm_pwO`, `xt_mlm_tyC4`, `xt_qarx_tyS4m8_te`, `xt_mlm_udR15e6`, `xt_mlm_xnXE` and `xt_jtokXE_xn`. A PAWS-X mask vs random transplant therefore needs at least one new run.

### Needs to leave this VM

| Path | Size | Why |
|---|---|---|
| `~/research/runs/exp001/{mlm,mcm}/encoder`, `runs/exp002/mlm15dyn/encoder` | 1.13 GB each | Only copies |
| `~/research/runs/exp002/mcm_probe` | 1.7 GB | Only copy |
| `~/research/runs/exp002/**/ft`, logs, `steps.jsonl`, `probe.jsonl` | under 10 MB | Not in any archive |
| `~/research/backup/*.tar.gz` | 0.39 GB | Rebuilt data and pilot logs; checksums pass |

This VM's service account can list `gs://dataset-irsl-sbu`, which holds nothing from this project at the top level. Write access was not tested.

### Local resources

- **GPU:** L4, 23 GB, idle. **RAM:** 15 GB. **CPU:** 4 cores.
- **Disk:** 11 GB free of 97. The largest item is BEIR (32 GB), which the TyDiQA work does not use but the frozen manifest covers.
- **Environment:** `~/venvs/research` matches the frozen versions and has no broken requirements.

## D. Scientific evidence audit

### Reported numbers

All 20 prediction files were rescored and match their saved scores. **The three reported means are correct.** Intervals below are 95% bootstraps over articles; they do not cover pretraining variance.

| Comparison | Mean gap | Fine-tuning seeds won | Without Bengali and Telugu |
|---|---|---|---|
| MCM - plain XLM-R | +5.03 [3.92, 6.13] | 5 of 5 | +4.12 |
| MCM - content-mask MLM | +3.38 [2.39, 4.39] | 5 of 5 | +2.24 |
| **MCM - standard MLM** | **+2.48 [1.50, 3.45]** | **4 of 5** | **+1.57 [0.54, 2.64]** |
| Standard MLM - plain XLM-R | +2.55 [1.85, 3.24] | 5 of 5 | +2.55 |
| Content-mask - standard MLM | -0.91 [-1.54, -0.27] | 1 of 5 | -0.66 |

A paired t interval over the five fine-tuning seeds for MCM - standard MLM is **-0.20 to +5.15**. The lead is not secure even at that level.

| Arm | ar | bn | en | fi | id | ko | ru | sw | te |
|---|---|---|---|---|---|---|---|---|---|
| Plain XLM-R | 43.5 | 37.0 | 60.5 | 46.0 | 53.1 | 38.9 | 51.4 | 51.1 | 39.1 |
| Content-mask MLM | 46.3 | 39.5 | 63.2 | 48.2 | 57.4 | 40.8 | 52.0 | 49.6 | 38.2 |
| Standard MLM | 46.2 | 41.7 | 62.7 | 47.1 | 58.6 | 42.0 | 52.6 | 53.0 | 39.5 |
| MCM | 48.2 | 46.2 | 64.3 | 51.8 | 60.2 | 43.5 | 53.2 | 52.0 | 46.2 |
| MCM - standard MLM | +2.0 | **+4.6** | +1.6 | **+4.7** | +1.6 | +1.5 | +0.6 | -1.0 | **+6.7** |

Bold gaps have intervals that exclude zero.

### MCM stability

The prediction term is 1000 x (1 - cosine). Measured on 256 fixed rows (32 in each of 8 languages) with dropout off:

| Step | Predictor-teacher cosine | Error relative to predicting the mean | Student variance | Student effective rank | Student-teacher cosine, same clean input |
|---|---|---|---|---|---|
| 0 | -.064 | 1020 | .0022 | 19.3 | 1.000 |
| 300 | .999 | 1.98 | .0003 | 49.0 | .997 |
| 500 | .999 | 1.19 | .11 | 3.8 | **.003** |
| 1,000 | .973 | .57 | .37 | 18.5 | .561 |
| 2,000 | .880 | .40 | .71 | 20.2 | .837 |
| 3,000 | .910 | .26 | .71 | 15.1 | .922 |
| 4,000 | .921 | .23 | .73 | 15.0 | .966 |

- **Near-collapse, then recovery.** By step 250 the student's variance had fallen 12-fold. The low loss around step 500 is a constant prediction of a nearly constant target, not learning.
- **The later loss rise is not divergence.** The teacher's variance grew about 1,000-fold from its low point near step 300, so the target became harder. Error relative to predicting the mean kept falling, to .23.
- **Abrupt shift, unexplained.** Between steps 300 and 500 the student's CLS direction became unrelated to the teacher's, and the teacher then followed it.
- **No final collapse by step 4,000,** but the predictor output has a low effective rank (7.2).
- **The anti-collapse terms do almost nothing.** At the sampled steps the prediction term's gradient is about 14 to 1,100 times the kNN term's and over 400,000 times the variance and covariance terms'. They cannot be credited for the recovery.
- **Clipping is always on.** All 4,000 steps exceeded the limit of 1.0 (smallest 4.9; typically about 4,000 late on). The logged steps of both MLM arms were all clipped too.
- **EMA gap:** student-teacher parameter distance peaks near .0006 of the initial norm around step 700, then halves to .0003.
- **Norms:** student and teacher CLS norms stay between about 18.7 and 20.6. The predictor's output norm peaks above 500 near step 400.

Not measured: steps 4,001 to 7,596 apart from the loss, which ends near 57 (cosine about .94), and whether other seeds recover the same way. **A seed that fails to recover is a real replication risk.**

### Mechanism claims

| Claim | Status | Evidence |
|---|---|---|
| PAWS-X 86.78 vs 85.48 | **Documented** | Report section 16.1, recipes present. One pretraining seed; no scores, rows or encoders here |
| Layers 7-9 transplant recovers 63% | **Unsupported** | No script, output or text in any branch |
| Moved-word vs changed-word | **Unsupported** | None found |
| Word-swap discrimination across languages | **Unsupported** | None found |
| Translation alignment degrades while transfer improves | **Partly documented** | Section 15.1-15.2: the QA recipe scores 46.89 on Tatoeba vs 73.87 for MLM and 55.48 for base. It concerns the QA recipe, not PAWS-X |
| PAN-X entity reliance 16.4x vs 2.2x | **Unsupported** | Only F1 is documented (60.87 vs 59.19), and the report calls PAN-X noisy |
| Full-translation teacher targets help retrieval | **Documented** | Unmasked 78.86 / 71.48 vs masked 77.57 / 70.77 (Tatoeba / BUCC) |
| Same-sentence control loses the benefit | **Unsupported** | None found |

Unsupported means the artifacts are not accessible, not that the claim is false. Keep these out of the manuscript until they are.

### What can be said now

1. On these selection questions, with this one pretraining run each, MCM scored above every baseline.
2. Standard MLM improves on plain XLM-R, so it is a credible baseline and should be the main comparator.
3. The content-word mask did not help MLM here. The two MLM arms differ in mask type, amount and redrawing, so the cause is unknown.

### What cannot be said yet

| Issue | Why it matters |
|---|---|
| **One pretraining seed per arm** | No claim about the objective is supported |
| **Nothing here tests selective masking** | No random-mask or no-mask MCM arm exists on this corpus. The documented TyDiQA mask gain is only +0.50, below the project's own +0.9 bar |
| **MCM's EMA was tuned on TyDiQA dev** | That set cannot confirm MCM, and MLM had no equal tuning |
| **The selection set has been read for four arms** | It is development data now |
| **Two changes at once** | MCM differs from MLM in both the loss and which network sees the mask |
| **Short fine-tuning** | 315 steps against a 500-step warmup, so the learning rate peaks near 1.9e-5. MCM may be helping adaptation speed rather than final quality |
| **Unequal compute** | 45 minutes of pretraining for MCM vs 30 for MLM at equal steps |
| **Contrastive baseline absent here** | The documented TyDiQA contrastive score (54.38) is only 0.67 below MCM |

## E. Remaining implementation work

| Need | What exists | What is missing |
|---|---|---|
| **Replication (P0)** | Trainer, evaluator, frozen corpus, written plan | Corpus builder with `confirm.jsonl`; pretraining-seed option (fixed at 42 in `config.json`); `confirm` split that saves predictions unscored; standard MLM as a main arm in the launcher and comparison; analysis by pretraining seed |
| **Mask controls for MCM (P0)** | Random and no-mask options in `pretrain_x.py` | Both as arms in `exp001/train.py`, with matched token counts |
| Baseline and stability reports (P0) | Data and scripts | `exp002_baseline_analysis.md`, `mcm_stability_audit.md`, refreshed registry and result files |
| Six-layer encoder (P1) | `pretrain_x.py --init` takes a local checkpoint | Layer-dropping script, matched MLM and MCM configs, plain six-layer baseline, smoke test |
| Few-shot evaluation (P1) | `xtreme_ft.py --n_train`, marked as smoke-test only | Fixed nested subsets, a schedule for small data, an `evaluate.py` option |
| Semantic probes (P1) | `why/bc_probe.py`: mask sensitivity and a ridge content probe | Paths point to `/tmp/tudao`; no paraphrase, word-order or entity probes; its TyDiQA probe rows overlap training (use a cleaned set) |
| Invariance vs sensitivity (P1) | PAWS-X and XNLI data are cached | Matched meaning-preserving and meaning-changing edits, and a scorer |
| Cross-task teacher views (P1) | `pretrain_x.py` view and mask options | Row files for PAWS-X, PAN-X and retrieval; a driver crossing views with tasks |
| Layer transplantation (P1) | Nothing | Full script, with random-layer and reverse-direction controls |
| PAN-X and UD-POS scoring (P1) | `xtreme_ft.py` | The `seqeval` package is not installed |

**Design conflict to settle.** The replication plan names content-mask MLM as the only comparator. Standard MLM is stronger and should be added as a primary comparator, recorded before any new result is seen.

## F. Prioritized GPU queue

One L4, one job at a time. **Measured** = timed here. **Est.** = scaled from measured runs.

| # | Class | Job | Runtime | Peak VRAM | Disk | Depends on |
|---|---|---|---|---|---|---|
| 1 | **P0** | Seed 43: MCM, standard MLM, content-mask MLM, 5 fine-tunes each; plus plain XLM-R on the new fine-tuning file | About 2.7 h (measured rates) | 10 GB | 3.4 GB | New corpus, seed option, smoke test |
| 2 | **P0** | Seeds 44 and 45, same arms | About 5 h (measured rates) | 10 GB | 6.8 GB | Job 1, freed disk |
| 3 | **P0** | Random-mask MCM, seeds 43 to 45 | About 3 h est. | 10 GB | 3.4 GB | New arm |
| 4 | **P0** | No-mask MCM, seeds 43 to 45 | About 3 h est. | 10 GB | 3.4 GB | New arm |
| 5 | P1 | Six-layer MLM and MCM, 3 seeds, plus baseline | About 3.5 h est. | 6-8 GB est. | 4 GB est. | Layer-dropping script |
| 6 | P1 | Few-shot TyDiQA: 4 encoders x 3 sizes x 5 seeds | About 2 h est. | 10 GB | Small | Subsets, schedule |
| 7 | P1 | Frozen-encoder and invariance probes | Under 1 h est. | Under 8 GB est. | Small | Probe data |
| 8 | P1 | Layer transplants between existing TyDiQA encoders | About 13 min per variant (measured fine-tuning) | 10 GB | 1.1 GB each, temporary | Transplant script |
| 9 | P1 | PAWS-X mask vs random MCM and standard MLM, 1 seed | About 6-9 h est. | 10-14 GB est. | 3.4 GB | Row files recovered or rebuilt |
| 10 | P1 | PAN-X, same design | About 6-10 h est. | 10-14 GB est. | 3.4 GB | Row files, `seqeval` |
| 11 | P1 | Contrastive baseline on TyDiQA, 3 seeds | About 3 h est. | 10-14 GB est. | 3.4 GB | Translated row pairs |
| 12 | P2 | Fixed-mask 15% MLM or redrawn-mask MCM, 1 seed | About 1 h each est. | 10 GB | 1.1 GB | None |
| 13 | P2 | Retrieval with same-sentence control | About 4-8 h est. | 10-14 GB est. | 2.3 GB | OPUS row file |

Checkpoints need another 4.2 GB each, 8.4 GB during a save. Runs last 45 minutes at most, so turning off mid-run checkpoints is safe and lets seed 43 fit in the 11 GB free. Seeds 44 and 45 need about 5 to 10 GB more.

**Power.** With three seeds, the 95% interval is the mean gap plus or minus about 2.5 times the standard deviation of the gaps. If that is 1.5 points, a 2.5-point lead would not be significant; five seeds would cut the margin from 3.7 to 1.9. Plan for possible seeds 46 and 47 in every arm.

## G. Recommended immediate assignment

**Independent pretraining replication on TyDiQA, starting with seed 43: MCM vs standard 15% MLM, with content-mask MLM as the matched control.**

- **Why this one:** every other ACL claim rests on MCM beating a credible baseline, and that currently has a sample of one.
- **Why here:** this VM already has the verified corpus, weights, environment and launcher. No such run exists here. **Confirm that no other server has started seeds 2 or 3**, which cannot be checked from this machine.
- **What would count:** the plan's existing rule, applied to standard MLM as well. All three gaps positive with a mean of at least +0.9 supports the claim; a mean of zero or below does not; anything else is inconclusive.

**Before launch, no GPU training needed:**

1. Build and freeze a new corpus with `confirm.jsonl` removed from training.
2. Add the seed option and standard MLM as a primary arm under a new experiment name. Leave Experiment 001 files alone.
3. Run the 100-step smoke test for all three arms.
4. Copy the three trained encoders and Experiment 002 logs off this machine.

Do not score `confirm.jsonl` until all seeds are finished.

## Cannot be verified from this server

- Whether jobs are running, or seeds 2 and 3 exist, on any other machine.
- Whether `/tmp/tudao` or `/home/tudao` still exists, and the true size of anything there.
- Any documented PAWS-X, PAN-X, MLQA, XQuAD, XNLI, UD-POS or retrieval score, or the code version behind it.
- Whether the rebuilt TyDiQA rows equal the originals.
- Whether this VM can write to the storage bucket.
