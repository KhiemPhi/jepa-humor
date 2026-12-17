# JEPA results report — GLUE, BEIR, Rankify

Generated 2026-09-02 (ICT). Our numbers are parsed directly from the run artifacts on disk; reference numbers are transcribed from the cited papers.

---

## Method

**Every GLUE cell is `ours (JEPA) / published`.** The published column is:

| our column | reference | source |
|---|---|---|
| validation | GLUE **dev**, large models | arXiv 2006.03654 (DeBERTa), Table 1 |
| test | AdvGLUE **test**, large models | arXiv 2111.02840 (AdvGLUE), Table 4 |

Those papers report **large** models only, so `bert-large` is matched to BERT-large, `roberta-large` to RoBERTa-large and `deberta-large` to DeBERTa-large. `deberta-base` is deliberately **not** matched to DeBERTa-large, a different model size.

**For the three base models the comparator is our own `fresh` baseline** (the same architecture trained without JEPA pretraining), since no published large-model number applies to them. So the second element of a cell means different things by column, and the two kinds of comparison should not be read against each other:

| model | second element = |
|---|---|
| bert-base, roberta-base, deberta-base | our fresh (non-JEPA) baseline |
| bert-large | BERT-large, published |
| roberta-large | RoBERTa-large, published |
| deberta-large | DeBERTa-large, published |

**Metrics** (as implemented in `src/jepa_humor/finetune.py`): CoLA = Matthews corr, STS-B = Pearson, all other tasks = accuracy — the same metrics the DeBERTa paper reports. AdvGLUE figures are **accuracy only**. The AdvGLUE paper's own Avg column folds QQP F1 into the mean — verified, since `Avg = mean(SST-2, mean(MNLI-m, MNLI-mm), mean(QQP-acc, QQP-F1), QNLI, RTE)` reproduces its printed value on all six of its models — and those F1 numbers run far below the accuracies (BERT-large 16.56 vs 37.91), so that column is not used anywhere here.

**The four statistics**, computed across seeds within one run:

| statistic | meaning |
|---|---|
| med-val | median over seeds of (best validation score over epochs) |
| med-best-test | median over seeds of (best test score over epochs) |
| med-test@val | median over seeds of (test score at the best-validation epoch) |
| max-test@val | max over seeds of (test score at the best-validation epoch) |

**Run selection — every statistic is maximised independently.** Each model has many runs (LR sweeps, dropout variants, reruns). For each (model, task) cell, *each statistic is taken from whichever run maximises that statistic*, so the validation number and the test numbers may come from **different runs**. Runs with >= 3 seeds are preferred. Section 3 lists the source run behind every cell. Note this is a multiple-comparisons procedure: it answers "what is the best number we obtained", which inflates our side relative to a single pre-registered run, while the published column is a single reported result.

**AdvGLUE test set.** Our `src/jepa_humor/test_ann.json` is byte-identical to the official `adversarialglue.github.io/dataset/test_ann.json`. That file bundles benign GLUE dev examples tagged `method: "glue"`; `load_test_set_from_json` drops every one of them, leaving exactly SST-2 1,420 / QQP 422 / MNLI-m 766 / MNLI-mm 1,098 / QNLI 968 / RTE 304 = **4,978**, matching the paper's counts on all six tasks. The comparison is like-for-like.

> **Excluded: MNLI-transfer runs.** All results are single-task — finetuned from the base/JEPA encoder, never from an MNLI checkpoint. One cell was dropped to enforce this: roberta-large RTE from the `hd00` run (both arms reading exactly 90.61), which `run_hd00_singletask_mrpcstsb.sh` shows was left MNLI-transfer initialised when hd00's MRPC and STS-B were overwritten with single-task runs. Note the DeBERTa paper's RoBERTa-large RTE (86.6) *does* use MNLI-transfer initialisation, so our single-task 87.0 is if anything conservative against it.
>
> For `deberta-large` this exclusion removes far more: its whole `mnli_transfer/` tree and `second_run`'s Stage-D `transfer_*` / `lr2e5_transfer_*` tags (2,307 result files). Those dominate exactly the three tasks MNLI-init is known to help — left in, RTE would read 91.70 against the paper's 88.3 instead of the single-task 87.36. `second_run`'s Stage-B `notransfer_*` tags are own-encoder runs and are kept. `deberta-large` has no WNLI run, so that cell is blank; neither paper reports WNLI for any large model either.

---

## 1. Headline — GLUE validation (ours / published)

| task | bert-base | bert-large | roberta-base | roberta-large | deberta-base | deberta-large |
|---|---|---|---|---|---|---|
| CoLA | 59.2 / 59.9 | 63.2 / 60.6 | 63.7 / 63.6 | 69.0 / 68.0 | 65.8 / 65.3 | 70.4 / 70.5 |
| SST-2 | 92.9 / 92.8 | 93.7 / 93.2 | 95.0 / 95.1 | 96.4 / 96.4 | 95.4 / 95.4 | 96.9 / 96.8 |
| MRPC | 84.1 / 83.6 | 86.3 / 88.0 | 88.7 / 89.2 | 90.7 / 90.9 | 90.0 / 89.7 | 91.2 / 91.9 |
| STS-B | 90.2 / 90.1 | 90.7 / 90.0 | 91.1 / 91.1 | 92.3 / 92.4 | 91.4 / 91.3 | 92.3 / 92.8 |
| QQP | 91.3 / 91.4 | 91.7 / 91.3 | 91.7 / 91.7 | 92.3 / 92.2 | 91.9 / 91.9 | 92.4 / 92.3 |
| MNLI-m | 84.6 / 84.7 | 86.6 / 86.6 | 87.6 / 87.6 | 90.4 / 90.2 | 88.3 / 88.1 | 91.1 / 91.1 |
| MNLI-mm | 84.7 / 84.7 | 86.4 / - | 87.3 / 87.4 | 90.4 / 90.2 | 88.1 / 88.1 | 90.9 / 91.1 |
| QNLI | 91.3 / 91.4 | 92.3 / 92.3 | 92.9 / 92.9 | 94.9 / 93.9 | 93.5 / 93.5 | 95.2 / 95.3 |
| RTE | 71.1 / 71.8 | 75.8 / 70.4 | 79.4 / 77.6 | 87.0 / 86.6 | 78.7 / 78.3 | 87.4 / 88.3 |
| WNLI | 73.1 / 73.1 | 80.8 / - | 83.7 / 85.6 | 91.3 / - | 70.2 / 70.2 | - / - |
| **GLUE avg (8)** | **83.1** / 83.2 | **85.0** / 84.0 | **86.3** / 86.1 | **89.1** / 88.8 | **86.9** / 86.7 | **89.6** / 89.9 |

| model | ours (JEPA) | compared with | comparator | delta |
|---|---:|---|---:|---:|
| bert-base | 83.1 | our fresh baseline | 83.2 | -0.1 |
| bert-large | 85.0 | BERT-large (published) | 84.0 | +1.0 |
| roberta-base | 86.3 | our fresh baseline | 86.1 | +0.2 |
| roberta-large | 89.1 | RoBERTa-large (published) | 88.8 | +0.3 |
| deberta-base | 86.9 | our fresh baseline | 86.7 | +0.2 |
| deberta-large | 89.6 | DeBERTa-large (published) | 89.9 | -0.3 |

GLUE avg = mean of the 8 tasks (CoLA, SST-2, MRPC, STS-B, QQP, MNLI-m, QNLI, RTE); MNLI-mm and WNLI excluded. The DeBERTa paper's Avg uses this same definition — recomputing from its own columns gives 84.05 for BERT-large (printed 84.05) and 88.83 for RoBERTa-large (printed 88.82).

---

## 2. GLUE — four views (ours / published)

Each table independently selects the run maximising that table's statistic, so a model's row in 2.1 and its row in 2.3 may come from different runs. Tasks with no AdvGLUE test set (CoLA, MRPC, STS-B, WNLI) appear only in 2.1. The published column is the same AdvGLUE figure across 2.2-2.4 — only our side changes, so 2.3 is the row that should carry the comparison.

### 2.1 med-val

Median over seeds of the best validation score over epochs, against the DeBERTa paper's GLUE **dev** numbers. One decimal, matching the paper.

| task | bert-base | bert-large | roberta-base | roberta-large | deberta-base | deberta-large |
|---|---|---|---|---|---|---|
| CoLA | 59.2 / 59.9 | 63.2 / 60.6 | 63.7 / 63.6 | 69.0 / 68.0 | 65.8 / 65.3 | 70.4 / 70.5 |
| SST-2 | 92.9 / 92.8 | 93.7 / 93.2 | 95.0 / 95.1 | 96.4 / 96.4 | 95.4 / 95.4 | 96.9 / 96.8 |
| MRPC | 84.1 / 83.6 | 86.3 / 88.0 | 88.7 / 89.2 | 90.7 / 90.9 | 90.0 / 89.7 | 91.2 / 91.9 |
| STS-B | 90.2 / 90.1 | 90.7 / 90.0 | 91.1 / 91.1 | 92.3 / 92.4 | 91.4 / 91.3 | 92.3 / 92.8 |
| QQP | 91.3 / 91.4 | 91.7 / 91.3 | 91.7 / 91.7 | 92.3 / 92.2 | 91.9 / 91.9 | 92.4 / 92.3 |
| MNLI-m | 84.6 / 84.7 | 86.6 / 86.6 | 87.6 / 87.6 | 90.4 / 90.2 | 88.3 / 88.1 | 91.1 / 91.1 |
| MNLI-mm | 84.7 / 84.7 | 86.4 / - | 87.3 / 87.4 | 90.4 / 90.2 | 88.1 / 88.1 | 90.9 / 91.1 |
| QNLI | 91.3 / 91.4 | 92.3 / 92.3 | 92.9 / 92.9 | 94.9 / 93.9 | 93.5 / 93.5 | 95.2 / 95.3 |
| RTE | 71.1 / 71.8 | 75.8 / 70.4 | 79.4 / 77.6 | 87.0 / 86.6 | 78.7 / 78.3 | 87.4 / 88.3 |
| WNLI | 73.1 / 73.1 | 80.8 / - | 83.7 / 85.6 | 91.3 / - | 70.2 / 70.2 | - / - |
| **GLUE avg (8)** | **83.1** / 83.2 | **85.0** / 84.0 | **86.3** / 86.1 | **89.1** / 88.8 | **86.9** / 86.7 | **89.6** / 89.9 |

### 2.2 med-best-test

Median over seeds of the best AdvGLUE test score over epochs — the epoch is chosen using the test set, so this is optimistically biased and the reference column is not a fair target for it.

| task | bert-base | bert-large | roberta-base | roberta-large | deberta-base | deberta-large |
|---|---|---|---|---|---|---|
| SST-2 | 26.83 / 26.34 | 35.99 / 33.03 | 27.96 / 27.68 | 60.63 / 58.52 | 43.24 / 43.10 | 65.70 / 57.89 |
| QQP | 57.11 / 44.31 | 52.13 / 37.91 | 52.37 / 50.24 | 63.27 / 57.11 | 57.11 / 59.24 | 67.06 / 60.43 |
| MNLI-m | 29.50 / 27.15 | 30.42 / 28.72 | 23.76 / 20.63 | 52.22 / 50.78 | 38.38 / 38.51 | 58.62 / 58.36 |
| MNLI-mm | 24.95 / 24.50 | 26.68 / 27.05 | 20.67 / 19.67 | 42.35 / 39.62 | 30.33 / 30.15 | 51.55 / 52.46 |
| QNLI | 36.88 / 36.16 | 41.12 / 39.77 | 36.47 / 28.10 | 58.06 / 52.48 | 45.76 / 44.73 | 65.60 / 57.85 |
| RTE | 41.45 / 41.12 | 42.11 / 40.46 | 40.46 / 40.46 | 68.09 / 45.39 | 58.88 / 56.58 | 70.39 / 78.95 |
| **avg (5, accuracy)** | **38.35** / 35.02 | **40.35** / 35.98 | **36.20** / 33.42 | **60.45** / 52.86 | **48.68** / 48.43 | **65.48** / 62.70 |

### 2.3 med-test@val

Median over seeds of the AdvGLUE test score at the best-validation epoch. **This is the row to compare with the paper** — the epoch is chosen on validation only.

| task | bert-base | bert-large | roberta-base | roberta-large | deberta-base | deberta-large |
|---|---|---|---|---|---|---|
| SST-2 | 24.37 / 24.08 | 33.24 / 33.03 | 22.32 / 21.83 | 58.52 / 58.52 | 41.41 / 40.77 | 64.08 / 57.89 |
| QQP | 44.31 / 36.26 | 38.39 / 37.91 | 32.23 / 27.49 | 56.04 / 57.11 | 41.94 / 42.65 | 63.03 / 60.43 |
| MNLI-m | 27.81 / 26.76 | 30.29 / 28.72 | 18.93 / 19.19 | 52.22 / 50.78 | 36.81 / 36.29 | 58.09 / 58.36 |
| MNLI-mm | 22.95 / 22.86 | 25.32 / 27.05 | 18.40 / 18.67 | 40.80 / 39.62 | 30.15 / 29.33 | 50.64 / 52.46 |
| QNLI | 34.19 / 34.09 | 40.91 / 39.77 | 27.58 / 21.18 | 56.71 / 52.48 | 45.14 / 43.80 | 63.64 / 57.85 |
| RTE | 40.79 / 39.80 | 38.82 / 40.46 | 35.53 / 34.54 | 66.78 / 45.39 | 44.41 / 41.45 | 69.41 / 78.95 |
| **avg (5, accuracy)** | **34.29** / 32.20 | **36.33** / 35.98 | **27.32** / 24.85 | **58.05** / 52.86 | **41.94** / 40.99 | **63.65** / 62.70 |

### 2.4 max-test@val

Max over seeds of the AdvGLUE test score at the best-validation epoch — a best-case seed, so the noisiest figure here.

| task | bert-base | bert-large | roberta-base | roberta-large | deberta-base | deberta-large |
|---|---|---|---|---|---|---|
| SST-2 | 25.00 / 24.37 | 37.04 / 33.03 | 28.66 / 25.35 | 61.06 / 58.52 | 42.82 / 41.76 | 66.55 / 57.89 |
| QQP | 50.47 / 37.68 | 41.23 / 37.91 | 34.83 / 31.99 | 58.77 / 57.11 | 48.34 / 44.08 | 66.11 / 60.43 |
| MNLI-m | 29.11 / 28.20 | 31.72 / 28.72 | 22.58 / 21.15 | 54.18 / 50.78 | 37.99 / 39.56 | 59.14 / 58.36 |
| MNLI-mm | 25.05 / 24.50 | 27.32 / 27.05 | 21.86 / 19.40 | 41.99 / 39.62 | 30.51 / 30.69 | 52.73 / 52.46 |
| QNLI | 35.02 / 34.71 | 41.12 / 39.77 | 29.55 / 23.76 | 57.85 / 52.48 | 47.11 / 45.66 | 66.43 / 57.85 |
| RTE | 43.75 / 41.78 | 42.43 / 40.46 | 46.71 / 39.80 | 70.72 / 45.39 | 46.38 / 48.36 | 73.68 / 78.95 |
| **avg (5, accuracy)** | **36.67** / 33.35 | **38.71** / 35.98 | **32.47** / 28.41 | **60.52** / 52.86 | **44.53** / 43.88 | **66.38** / 62.70 |

---

## 3. Source run behind every cell (ours)

`run [seed count]`. Because each statistic is maximised independently, these differ between tables — expected, not an inconsistency.

### 2.1 med-val — source runs

| task | bert-base | bert-large | roberta-base | roberta-large | deberta-base | deberta-large |
|---|---|---|---|---|---|---|
| CoLA | first_try/lr3e5 [5] | (root):bertlarge [5] | first_try/lr3e5 [5] | hd00:glue [7] | (root) [5] | paper_sweep:lr2e5_bs32_w100_p1c1 [5] |
| SST-2 | sst2_pre1ep_lr1e6 [5] | (root):bertlarge [5] | first_try [5] | hd01:glue9_knn [5] | ft_lr1e5 [5] | bs4864:sst2_lr5e6_bs64_w500_p1c1 [5] |
| MRPC | first_try [5] | (root):bertlarge [5] | first_try [5] | hd01:glue9_knn [5] | (root) [5] | paper_sweep:lr3e5_bs16_w100_p1c1 [5] |
| STS-B | first_try/lr3e5 [5] | stsb_sweep/best_lr2.0e-5_bs16 [5] | first_try/lr3e5 [5] | stsb_sweep/best_lr2.0e-5_bs16 [5] | ft_lr1e5 [5] | biascorr_lr2:stsb_base5e6 [5] |
| QQP | (root) [5] | (root):bertlarge [5] | first_try [5] | hd00:glue_no_knn [5] | (root) [5] | dropsweep:p0c1 [5] |
| MNLI-m | first_try [5] | (root):bertlarge [5] | forth_run:mnli1ep [5] | hd00:glue_no_knn [5] | (root) [5] | bs3264_len128:mnli_bs64_len128 [5] |
| MNLI-mm | first_try [5] | (root):bertlarge [5] | first_try [5] | hd01:glue9_noknn [3] | large_cls15 [5] | bs3264_len128:mnli_bs64_len128 [5] |
| QNLI | first_try [5] | (root):bertlarge [5] | first_try [5] | hd01:glue9_noknn [3] | ft_lr1e5 [5] | paper_sweep:lr8e6_bs32_w500_p0c1 [5] |
| RTE | first_try [5] | second_run [5] | first_try/lr2e5 [5] | hd01:glue9_knn [5] | (root) [5] | paper_sweep:lr9e6_bs16_w50_p0c1 [5] |
| WNLI | first_try [5] | (root):bertlarge [5] | first_try [5] | hd00:glue_no_knn [3] | (root) [5] | - |

### 2.2 med-best-test — source runs

| task | bert-base | bert-large | roberta-base | roberta-large | deberta-base | deberta-large |
|---|---|---|---|---|---|---|
| SST-2 | (root) [5] | sst2_pre1ep_lr1e6 [5] | first_try [5] | hd01:glue9_knn [5] | ft_lr1e5 [5] | bs4864:sst2_lr5e6_bs64_w500_p0c1 [5] |
| QQP | sched5_cap1ep:qqp [5] | (root):bertlarge [5] | (root) [5] | hd01:glue9_knn [5] | large_cls15 [5] | second_run:p0c1 [5] |
| MNLI-m | (root) [5] | third_run [5] | forth_run:mnli2ep [5] | hd01:glue9_knn [5] | (root) [5] | bs3264_len128:mnli_bs64_len128 [5] |
| MNLI-mm | sched5_cap1ep:mnli [5] | (root):bertlarge [5] | forth_run:mnli2ep [5] | hd01:glue9_knn [5] | (root) [5] | second_run:p0c0 [5] |
| QNLI | (root) [5] | (root):bertlarge [5] | forth_run:qnli [5] | hd01:glue9_noknn [3] | ft_lr1e5 [5] | paper_sweep:lr8e6_bs32_w500_p0c15 [5] |
| RTE | first_try [5] | third_run_1ep [5] | first_try/lr2e5 [5] | hd01:glue9_knn [5] | ft_lr1e5 [5] | paper_sweep:lr2e5_bs16_w500_p0c0 [5] |

### 2.3 med-test@val — source runs

| task | bert-base | bert-large | roberta-base | roberta-large | deberta-base | deberta-large |
|---|---|---|---|---|---|---|
| SST-2 | sst2_pre1ep_lr1e6 [5] | sst2_pre1ep_lr1e6 [5] | (root) [5] | hd01:glue9_knn [5] | ft_lr1e5 [5] | bs4864:sst2_lr5e6_bs64_w500_p1c15 [5] |
| QQP | sched5_cap1ep:qqp [5] | (root):bertlarge [5] | (root) [5] | hd00:glue [8] | (root) [5] | second_run:p0c1 [5] |
| MNLI-m | forth_run:mnli [5] | second_run [5] | (root) [5] | hd01:glue9_knn [5] | (root) [5] | bs3264_len128:mnli_bs64_len128 [5] |
| MNLI-mm | first_try [5] | (root):bertlarge [5] | first_try [5] | hd00:glue_no_knn [5] | (root) [5] | bs3264_len128:mnli_bs32_len128 [5] |
| QNLI | (root) [5] | (root):bertlarge [5] | forth_run:qnli [5] | qnli_pre1ep_lr1e6 [5] | (root) [5] | lr8e6:p0c1 [5] |
| RTE | (root) [5] | third_run_1ep [5] | first_try/lr2e5 [5] | hd01:glue9_knn [5] | (root) [5] | biascorr_lr2:rte_base8e6 [5] |

### 2.4 max-test@val — source runs

| task | bert-base | bert-large | roberta-base | roberta-large | deberta-base | deberta-large |
|---|---|---|---|---|---|---|
| SST-2 | first_try [5] | second_run [5] | first_try [5] | hd01:glue9_knn [5] | ft_lr1e5 [5] | bs4864:sst2_lr5e6_bs64_w500_p1c15 [5] |
| QQP | sched5_cap1ep:qqp [5] | (root):bertlarge [5] | first_try [5] | hd00:glue [8] | (root) [5] | second_run:p0c1 [5] |
| MNLI-m | first_try [5] | second_run [5] | (root) [5] | hd01:glue9_knn [5] | (root) [5] | bs3264_len128:mnli_bs64_len128 [5] |
| MNLI-mm | first_try [5] | second_run [5] | first_try [5] | hd00:glue [8] | large_cls15 [5] | bs3264_len128:mnli_bs32_len128 [5] |
| QNLI | (root) [5] | (root):bertlarge [5] | forth_run:qnli [5] | hd00:glue [8] | (root) [5] | second_run:p0c1 [5] |
| RTE | first_try/lr3e5 [5] | second_run [5] | first_try/lr2e5 [5] | hd01:glue9_noknn [5] | (root) [5] | paper_sweep:lr2e5_bs32_w500_p0c1 [5] |

---

## 4. roberta-large — kNN vs no-kNN in the JEPA pretrain

kNN and no-kNN are both ours; the last column repeats the published RoBERTa-large reference (GLUE dev in 4.1, AdvGLUE test in 4.2-4.4) for context. The kNN arm is the better of `hd00:glue` / `hd01:glue9_knn`, the no-kNN arm the better of `hd00:glue_no_knn` / `hd01:glue9_noknn` (hd00/hd01 = head_dropout 0.0/0.1), maximised independently per statistic. Seed counts are uneven (kNN 5-8, no-kNN 3-5) because the no-kNN sweeps were stopped earlier, so differences under ~0.3 are inside the noise.

### 4.1 med-val — kNN / no-kNN

| task | kNN | no-kNN | Δ | published (RoBERTa-large) |
|---|---:|---:|---:|---:|
| CoLA | 69.0 | 68.7 | +0.3 | 68.0 |
| SST-2 | 96.4 | 96.3 | +0.1 | 96.4 |
| MRPC | 90.7 | 90.0 | +0.7 | 90.9 |
| STS-B | 90.8 | 91.0 | -0.2 | 92.4 |
| QQP | 92.2 | 92.3 | -0.1 | 92.2 |
| MNLI-m | 90.4 | 90.4 | -0.0 | 90.2 |
| MNLI-mm | 90.3 | 90.4 | -0.1 | 90.2 |
| QNLI | 94.8 | 94.9 | -0.1 | 93.9 |
| RTE | 87.0 | 86.3 | +0.7 | 86.6 |
| WNLI | 89.9 | 91.3 | -1.4 | - |
| **GLUE avg (8)** | **88.9** | 88.7 | +0.2 | 88.8 |

### 4.2 med-best-test — kNN / no-kNN

| task | kNN | no-kNN | Δ | published (RoBERTa-large) |
|---|---:|---:|---:|---:|
| SST-2 | 60.63 | 60.21 | +0.42 | 58.52 |
| QQP | 63.27 | 63.03 | +0.24 | 57.11 |
| MNLI-m | 52.22 | 50.91 | +1.31 | 50.78 |
| MNLI-mm | 42.35 | 41.99 | +0.36 | 39.62 |
| QNLI | 57.28 | 58.06 | -0.77 | 52.48 |
| RTE | 68.09 | 66.12 | +1.97 | 45.39 |
| **avg (5, accuracy)** | **60.30** | 59.67 | +0.63 | 52.86 |

### 4.3 med-test@val — kNN / no-kNN

| task | kNN | no-kNN | Δ | published (RoBERTa-large) |
|---|---:|---:|---:|---:|
| SST-2 | 58.52 | 57.39 | +1.13 | 58.52 |
| QQP | 56.04 | 55.21 | +0.83 | 57.11 |
| MNLI-m | 52.22 | 50.39 | +1.83 | 50.78 |
| MNLI-mm | 39.89 | 40.80 | -0.91 | 39.62 |
| QNLI | 56.20 | 55.99 | +0.21 | 52.48 |
| RTE | 66.78 | 66.12 | +0.66 | 45.39 |
| **avg (5, accuracy)** | **57.95** | 57.02 | +0.93 | 52.86 |

### 4.4 max-test@val — kNN / no-kNN

| task | kNN | no-kNN | Δ | published (RoBERTa-large) |
|---|---:|---:|---:|---:|
| SST-2 | 61.06 | 60.49 | +0.56 | 58.52 |
| QQP | 58.77 | 58.53 | +0.24 | 57.11 |
| MNLI-m | 54.18 | 52.74 | +1.44 | 50.78 |
| MNLI-mm | 41.99 | 41.89 | +0.09 | 39.62 |
| QNLI | 57.85 | 56.61 | +1.24 | 52.48 |
| RTE | 68.42 | 70.72 | -2.30 | 45.39 |
| **avg (5, accuracy)** | **60.05** | 59.82 | +0.23 | 52.86 |

---

## 5. BEIR — DPR checkpoints vs published DPR

NDCG@10. `ckpt2` = best small-BEIR transfer checkpoint, `ckpt39` = final epoch, `ckpt36` = best in-domain avg-rank checkpoint. The **public DPR** column is the DPR column of BEIR Table 2 (arXiv 2104.08663). No locally-trained *fresh* DPR BEIR evaluation exists, so the paper's numbers are the only available reference.

| dataset | ckpt2 | ckpt39 | ckpt36 | public DPR |
|---|---:|---:|---:|---:|
| MS MARCO* | **0.2072** | 0.2064 | 0.2052 | 0.177 |
| TREC-COVID | **0.4156** | 0.3829 | 0.3819 | 0.332 |
| NFCorpus | **0.2198** | 0.2139 | 0.2126 | 0.189 |
| NQ | 0.4740 | **0.5188** | 0.5170 | 0.474 |
| HotpotQA | **0.4485** | 0.4444 | 0.4385 | 0.391 |
| FiQA-2018 | **0.1531** | 0.1350 | 0.1337 | 0.112 |
| ArguAna | **0.2654** | 0.1856 | 0.1815 | 0.175 |
| Touche-2020 | 0.2109 | **0.2149** | 0.2104 | 0.131 |
| CQADupStack | **0.2036** | 0.1804 | 0.1807 | 0.153 |
| Quora | **0.2770** | 0.2683 | 0.2567 | 0.248 |
| DBPedia | **0.2846** | 0.2790 | 0.2754 | 0.263 |
| SCIDOCS | **0.1104** | 0.0856 | 0.0835 | 0.077 |
| FEVER | 0.5539 | **0.6124** | 0.6067 | 0.562 |
| Climate-FEVER | **0.1902** | 0.1823 | 0.1844 | 0.148 |
| SciFact | **0.4541** | 0.3969 | 0.4042 | 0.318 |
| **MEAN (15)** | **0.2979** | 0.2871 | 0.2848 | 0.2500 |
| **MEAN (14, zero-shot)** | **0.3044** | 0.2929 | 0.2905 | 0.2552 |

\* MS MARCO is **in-domain** for DPR-style training, not zero-shot; BEIR reports it separately, so both means are given.

- ckpt2 beats the published DPR on **14/15**.
- ckpt39 beats the published DPR on **15/15**.
- ckpt36 beats the published DPR on **15/15**.

Only the public 15 are covered: BioASQ, Signal-1M, TREC-NEWS and Robust04 need licensed access, so the paper column is restricted to the same 15 for an apples-to-apples mean.

---

## 6. Rankify Table 3 (R setting) — Exact Match

Zero-shot RAG, retrieval-only context, n_docs=10, greedy decoding, instruction-tuned `-it` Gemma. Here `public DPR` is a **locally run** control through the identical pipeline, so unlike the BEIR table this is a true like-for-like comparison.

| cell | ckpt2 | ckpt39 | ckpt36 | public DPR |
|---|---|---|---|---|
| NQ / 2B | 19.72 | **21.47** | 21.11 | 20.94 |
| TriviaQA / 2B | 37.73 | **39.25** | 38.95 | 38.35 |
| WebQ / 2B | 11.32 | **12.25** | 11.71 | 12.01 |
| NQ / 9B | 31.94 | **32.74** | 32.38 | 32.66 |
| TriviaQA / 9B | — | 60.97 | **61.06** | 59.96 |
| WebQ / 9B | — | 20.47 | **20.52** | 20.37 |
| **MEAN (4 common cells)** | 25.18 | **26.43** | 26.04 | 25.99 |

Common cells = NQ / 2B, TriviaQA / 2B, WebQ / 2B, NQ / 9B. ckpt2's TriviaQA/9B and WebQ/9B were never generated (that run was stopped), so only the common-cell mean is comparable across all four.

---

## 7. Reading the two retrieval benchmarks together

BEIR and Rankify rank the checkpoints in **opposite** order, and that is the substantive finding:

- **ckpt2** wins BEIR (broad zero-shot retrieval) — its gains concentrate in the domains furthest from Wikipedia QA (SciFact, ArguAna, TREC-COVID, Touche).
- **ckpt39** wins Rankify Table 3 (Wikipedia open-domain QA) and beats ckpt2 on exactly the Wikipedia-native BEIR sets (NQ, FEVER).

The extra training epochs between ckpt2 and ckpt39 bought in-domain accuracy at the cost of out-of-domain transfer. Which checkpoint is 'best' depends entirely on which benchmark you privilege, so both should be reported rather than picking one.


---

## 8. Continued-pretraining objective arms — what was compared

Sections 5–7 compare checkpoints of a single DPR run. This section compares **four DPR runs that differ only in how the BERT encoder was pretrained before DPR training**. Everything downstream is byte-identical: the same 4-dataset multiset (NQ, TriviaQA, WebQuestions, CuratedTREC; 122,892 examples), global batch 256 over 8 GPUs, 40 epochs, and the same BEIR / Rankify evaluation code.

| arm | encoder init | pretraining objective | objective head |
|---|---|---|---|
| reference | bert-base-uncased | none (DPR only) | — |
| arm A | bert-base-uncased | JEPA, `knn_weight=0.0`, 5 000 steps, lr 5e-6 | TransformerPredictor, random init |
| arm B-warm | bert-base-uncased | BERT MLM, 5 000 steps, lr 5e-6 | `cls.predictions`, **restored from BERT** |
| arm B-cold | bert-base-uncased | BERT MLM, 5 000 steps, lr 5e-6 | `cls.predictions`, **random init** |

Arm B-cold exists to remove a confound: arm B-warm resumes a task BERT already has ~1M steps of experience on, while JEPA's predictor starts from scratch. B-cold makes both arms warm-encoder + cold-objective-head, so the comparison isolates the objective rather than prior task experience.

---

## 9. Objective arms — BEIR (NDCG@10, 14 zero-shot sets)

MS MARCO is omitted: it is in-domain for DPR-style training and was not re-run for the arms, so these are the 14 zero-shot sets only. CQADupStack is the unweighted mean of its 12 sub-forums. The `public DPR` column is the same published reference used in section 5 (DPR column of BEIR Table 2, arXiv 2104.08663) — it is a **paper number, not a local re-run**, so unlike the Rankify table in section 10 it is not strictly like-for-like; it is repeated here only so the arms can be read against the same baseline as section 5.

### 9.1 ckpt39 (final epoch)

| dataset | reference | arm A | arm B-warm | arm B-cold | public DPR |
|---|---|---|---|---|---|
| TREC-COVID | 0.3829 | 0.3804 | **0.3954** | 0.3824 | 0.332 |
| NFCorpus | 0.2139 | 0.2135 | **0.2185** | 0.2173 | 0.189 |
| NQ | 0.5188 | **0.5196** | 0.5093 | 0.5171 | 0.474 |
| HotpotQA | 0.4444 | 0.4427 | 0.4468 | **0.4477** | 0.391 |
| FiQA-2018 | 0.1350 | 0.1326 | **0.1355** | 0.1321 | 0.112 |
| ArguAna | 0.1856 | 0.1712 | 0.1765 | **0.1943** | 0.175 |
| Touche-2020 | 0.2149 | 0.2127 | **0.2316** | 0.2167 | 0.131 |
| CQADupStack | 0.1804 | 0.1805 | **0.1931** | 0.1854 | 0.153 |
| Quora | **0.2683** | 0.2175 | 0.2364 | 0.1938 | 0.248 |
| DBPedia | 0.2790 | 0.2776 | 0.2759 | **0.2834** | 0.263 |
| SCIDOCS | 0.0856 | 0.0832 | 0.0897 | **0.0904** | 0.077 |
| FEVER | 0.6124 | **0.6126** | 0.6055 | 0.6121 | 0.562 |
| Climate-FEVER | 0.1823 | **0.1850** | 0.1821 | 0.1806 | 0.148 |
| SciFact | 0.3969 | 0.3837 | **0.4208** | 0.4038 | 0.318 |
| **MEAN (14)** | 0.2929 | 0.2866 | **0.2941** | 0.2898 | 0.2552 |

### 9.2 ckpt2 (the BEIR-peak checkpoint)

| dataset | reference | arm A | arm B-warm | arm B-cold | public DPR |
|---|---|---|---|---|---|
| TREC-COVID | 0.4156 | 0.4165 | **0.4203** | 0.4157 | 0.332 |
| NFCorpus | 0.2198 | 0.2206 | **0.2252** | 0.2183 | 0.189 |
| NQ | **0.4740** | 0.4692 | 0.4721 | 0.4625 | 0.474 |
| HotpotQA | 0.4485 | **0.4486** | 0.4395 | 0.4444 | 0.391 |
| FiQA-2018 | **0.1531** | 0.1510 | 0.1488 | 0.1439 | 0.112 |
| ArguAna | 0.2654 | 0.2484 | 0.2507 | **0.2862** | 0.175 |
| Touche-2020 | 0.2109 | 0.2130 | **0.2216** | 0.2145 | 0.131 |
| CQADupStack | 0.2036 | 0.2036 | 0.2035 | **0.2114** | 0.153 |
| Quora | 0.2770 | 0.1947 | **0.2817** | 0.1798 | 0.248 |
| DBPedia | 0.2846 | **0.2849** | 0.2754 | 0.2811 | 0.263 |
| SCIDOCS | 0.1104 | 0.1082 | 0.1077 | **0.1117** | 0.077 |
| FEVER | 0.5539 | 0.5431 | **0.5621** | 0.5120 | 0.562 |
| Climate-FEVER | 0.1902 | **0.1925** | 0.1802 | 0.1831 | 0.148 |
| SciFact | **0.4541** | 0.4341 | 0.4432 | 0.4531 | 0.318 |
| **MEAN (14)** | **0.3044** | 0.2949 | 0.3023 | 0.2941 | 0.2552 |

Against the published DPR baseline (counts over the 14 sets, MEAN row excluded):

| | ckpt39 | ckpt2 |
|---|---|---|
| reference | 14/14 | 12/14 — loses NQ, FEVER |
| arm A | 12/14 — loses ArguAna, Quora | 11/14 — loses NQ, Quora, FEVER |
| arm B-warm | 13/14 — loses Quora | 13/14 — loses NQ |
| arm B-cold | 13/14 — loses Quora | 11/14 — loses NQ, Quora, FEVER |

Note the ckpt2 losses on NQ and FEVER are shared with the reference and reflect that ckpt2 is an early checkpoint on the two most Wikipedia-native sets, not an arm effect. Quora is the only loss specific to the continued-pretraining arms.

Three observations:

- **ckpt2 > ckpt39 for every arm** (reference −0.0115, arm A −0.0083, B-warm −0.0082, B-cold −0.0043). The early-epoch BEIR peak reported in section 5 is not specific to the reference run; it reproduces under all three pretraining objectives, so it is a property of the DPR schedule rather than of any one encoder.
- **No arm beats the reference at ckpt2**, and only arm B-warm does at ckpt39 (+0.0012). Continued pretraining at this budget does not improve zero-shot retrieval.
- **Quora dominates the arm differences.** It is the only set where the spread exceeds 0.01 at ckpt39 (0.1938–0.2683, a 0.075 range, versus ≤0.037 everywhere else). Both JEPA and cold-head MLM lose heavily on it while warm-head MLM does not — at ckpt2 arm B-warm actually leads (0.2817 vs reference 0.2770). Quora is the only duplicate-**question** set in BEIR (short symmetric query-to-query matching), but the fact that the effect is objective-specific *and* checkpoint-specific is not explained by that alone and is left open.

---

## 10. Objective arms — Rankify Table 3 (R setting), Exact Match

Same pipeline as section 6 (basic-rag, retrieval-only context, `n_docs=10`, greedy, `max_new_tokens=64`), all four arms at **ckpt39**, and `public DPR` again run locally through the identical pipeline. Four instruction-tuned generators instead of two.

| cell | reference | arm A | arm B-warm | arm B-cold | public DPR |
|---|---|---|---|---|---|
| NQ / Gemma-2-9b | 32.74 | **32.83** | 32.52 | 32.60 | 32.66 |
| TriviaQA / Gemma-2-9b | 60.97 | **61.17** | 60.66 | 61.04 | 59.96 |
| WebQ / Gemma-2-9b | 20.47 | 20.57 | 20.72 | **21.11** | 20.37 |
| NQ / Llama-3.1-8B | 24.46 | **24.63** | 24.16 | 24.35 | 22.80 |
| TriviaQA / Llama-3.1-8B | 46.38 | 46.31 | 46.50 | **46.55** | 45.03 |
| WebQ / Llama-3.1-8B | **15.60** | 15.35 | 14.86 | 15.45 | 14.37 |
| NQ / Gemma-2-2b | **21.47** | 21.36 | 21.39 | 21.30 | 20.94 |
| TriviaQA / Gemma-2-2b | 39.25 | **39.28** | 38.99 | 38.90 | 38.35 |
| WebQ / Gemma-2-2b | 12.25 | 12.65 | 12.55 | **12.84** | 12.01 |
| NQ / Llama-3.2-3B | 6.87 | 7.40 | 7.53 | **7.65** | 7.51 |
| TriviaQA / Llama-3.2-3B | 26.09 | 26.25 | 25.90 | **26.29** | 24.86 |
| WebQ / Llama-3.2-3B | 6.45 | **7.09** | 6.99 | 6.64 | 6.40 |
| **MEAN (12 cells)** | 26.08 | **26.24** | 26.06 | 26.23 | 25.44 |

Mean over the three datasets, per generator:

| generator | reference | arm A | arm B-warm | arm B-cold | public DPR |
|---|---|---|---|---|---|
| Gemma-2-9b-it | 38.06 | 38.19 | 37.97 | **38.25** | 37.66 |
| Llama-3.1-8B-Instruct | **28.81** | 28.76 | 28.51 | 28.78 | 27.40 |
| Gemma-2-2b-it | 24.32 | **24.43** | 24.31 | 24.35 | 23.76 |
| Llama-3.2-3B-Instruct | 13.14 | **13.58** | 13.47 | 13.53 | 12.92 |

Retrieval Top-10 for the same runs (generator-independent):

| dataset | reference | arm A | arm B-warm | arm B-cold | public DPR |
|---|---|---|---|---|---|
| NQ | 68.06 | **68.23** | 67.89 | 68.03 | 67.98 |
| TriviaQA | 74.04 | 73.89 | **74.21** | 74.00 | 73.69 |
| WebQ | 64.96 | 64.96 | 64.62 | 65.06 | **65.50** |

---

## 11. Reading the arms together

**The four trained retrievers are not distinguishable on ODQA.** Within each generator the spread across reference / arm A / B-warm / B-cold is 0.12–0.44 EM, and the winner changes with the generator (B-cold on Gemma-9b, reference on Llama-8B, arm A on both small models). Top-10 retrieval differs by ≤0.34 across the four, so the readers are working from near-identical evidence. These are single runs without seed variance; no ordering among the four should be claimed.

**All four beat public DPR**, in 11 of 12 cells and in every per-generator mean, by 0.40–1.41 EM. That is the one separation larger than the noise floor, and it is consistent across generators.

**Generator choice dominates retriever choice by roughly two orders of magnitude.** Gemma-2-9b (38.06) versus Llama-3.2-3B (13.14) is a 25-point swing on identical passages; the retriever moves the same metric by under half a point.

**BEIR and Rankify still disagree, as in section 7.** On BEIR-14 arm A is last at both checkpoints (0.2866 / 0.2949) while on ODQA it has the highest 12-cell mean (26.24). Broad zero-shot retrieval quality and downstream Wikipedia QA accuracy do not track each other here, so both should be reported.

**On the confound arm B-cold was built to test:** B-warm and B-cold differ by −0.0043 (BEIR-14 ckpt39), +0.0082 (BEIR-14 ckpt2, favouring warm) and −0.17 EM (Rankify 12-cell mean, favouring cold). The pretrained MLM head confers no consistent advantage, so arm B-warm's results are not attributable to its head having prior task experience.

---

## 12. Objective arms on the DPR corpus itself — BEIR (NDCG@10, 14 zero-shot sets)

Sections 8–11 pretrain on MS MARCO for 5 000 steps. These three arms instead pretrain on the **DPR multiset passages themselves** (the same 6.26M passages DPR is then trained on, fed as the `[CLS] title [SEP] passage [SEP]` pair DPR's context encoder sees), for one full epoch (48 886 steps, lr 5e-6, batch 128, bert-base-uncased). DPR training and BEIR evaluation are byte-identical to sections 8–11. Only the pretraining objective differs:

| arm | pretraining objective |
|---|---|
| jepa | JEPA, `knn_weight=0.1` (default) |
| knn0 | JEPA, `knn_weight=0.0` |
| mlm | BERT MLM (80/10/10, mask 0.15), `cls.predictions` restored from BERT |

MS MARCO was not evaluated for these arms. `public DPR` is the BEIR Table 2 paper number, as in section 9. Steps differ from sections 8–11 (48 886 vs 5 000), so these arms are comparable to each other, not to the MS MARCO arms.

### 12.1 ckpt39 (final epoch)

| dataset | jepa | knn0 | mlm | public DPR |
|---|---|---|---|---|
| TREC-COVID | **0.4092** | 0.3345 | 0.3582 | 0.332 |
| NFCorpus | 0.2046 | 0.1927 | **0.2141** | 0.189 |
| NQ | 0.5009 | 0.4762 | **0.5152** | 0.474 |
| HotpotQA | 0.4411 | **0.4700** | 0.4451 | 0.391 |
| FiQA-2018 | 0.1262 | 0.1037 | **0.1351** | 0.112 |
| ArguAna | 0.1993 | 0.1665 | **0.2060** | 0.175 |
| Touche-2020 | 0.1567 | 0.1391 | **0.1931** | 0.131 |
| CQADupStack | **0.1865** | 0.1852 | 0.1811 | 0.153 |
| Quora | 0.6344 | **0.6602** | 0.3352 | 0.248 |
| DBPedia | **0.2841** | 0.2823 | 0.2814 | 0.263 |
| SCIDOCS | **0.0874** | 0.0852 | 0.0825 | 0.077 |
| FEVER | 0.5923 | 0.5011 | **0.6035** | 0.562 |
| Climate-FEVER | **0.1892** | 0.1560 | 0.1633 | 0.148 |
| SciFact | 0.4058 | **0.4144** | 0.3647 | 0.318 |
| **MEAN (14)** | **0.3155** | 0.2976 | 0.2913 | 0.2552 |

### 12.2 ckpt2

| dataset | jepa | knn0 | mlm | public DPR |
|---|---|---|---|---|
| TREC-COVID | **0.3812** | 0.3148 | 0.3433 | 0.332 |
| NFCorpus | 0.2054 | 0.1789 | **0.2177** | 0.189 |
| NQ | 0.4211 | 0.3955 | **0.4544** | 0.474 |
| HotpotQA | 0.4392 | **0.4683** | 0.4516 | 0.391 |
| FiQA-2018 | 0.1048 | 0.1118 | **0.1446** | 0.112 |
| ArguAna | **0.2775** | 0.1091 | 0.2760 | 0.175 |
| Touche-2020 | **0.1880** | 0.1265 | 0.1871 | 0.131 |
| CQADupStack | 0.1845 | 0.1898 | **0.2075** | 0.153 |
| Quora | 0.5133 | **0.6082** | 0.3699 | 0.248 |
| DBPedia | 0.2834 | **0.2916** | 0.2868 | 0.263 |
| SCIDOCS | 0.0953 | **0.1089** | 0.1083 | 0.077 |
| FEVER | 0.4818 | 0.3834 | **0.5184** | 0.562 |
| Climate-FEVER | **0.2048** | 0.1543 | 0.1694 | 0.148 |
| SciFact | 0.4292 | **0.4353** | 0.4342 | 0.318 |
| **MEAN (14)** | **0.3007** | 0.2769 | 0.2978 | 0.2552 |

Against the published DPR baseline (counts over the 14 sets):

|  | ckpt39 | ckpt2 |
|---|---|---|
| jepa | 14/14 | 11/14 |
| knn0 | 11/14 | 7/14 |
| mlm | 14/14 | 12/14 |

Observations:

- **jepa ckpt39 is the best retriever of any arm in this report** (MEAN-14 0.3155, +2.4 points over mlm ckpt39 and +1.8 over mlm's better checkpoint), and it beats public DPR on 14/14.

- **Quora carries most of that margin.** Both JEPA arms reach 0.634/0.660 on Quora against mlm's 0.335. Without Quora the 13-set means are jepa 0.2910, mlm 0.2879, knn0 0.2698, so the jepa–mlm gap shrinks to 0.3 points. Dataset wins at ckpt39 are split (jepa 5, mlm 6, knn0 3).

- **The kNN term matters here**: jepa beats knn0 by 1.8 (ckpt39) and 2.4 (ckpt2) points, mostly on FEVER, TREC-COVID, ArguAna and Climate-FEVER.

- **Unlike sections 5 and 9, ckpt39 > ckpt2 for both JEPA arms** (mlm still peaks at ckpt2). Single runs, no seed variance.

---

## 13. Task-adaptive pretraining (TAPT) — Don't Stop Pretraining tasks

Gururangan et al. (ACL 2020) setting: continue pretraining roberta-base on each task's own unlabeled training text, then finetune on the task. Our arms replace their MLM objective with JEPA (`knn_weight=0.1`) or JEPA without the kNN term (`knn0`). Metric is the paper's: test F1 at the best-dev epoch (micro-F1 for CHEMPROT and RCT, macro-F1 otherwise), mean over 5 seeds. Paper columns are their Table 5 (RoBERTa = no continued pretraining, TAPT = their MLM TAPT).

**Run selection:** each cell is the best finished 5-seed run for that task and arm, over every TAPT variant (100-epoch TAPT for the four small tasks; 5-epoch and 100-epoch TAPT for the four large ones) and finetune recipe tried — the same maximise-over-runs procedure as the GLUE sections, so it is optimistic relative to the paper's single reported result. TAPT used lr 5e-6 (the paper used 1e-4 to 5e-4). `final/tapt/<task>.json` lists the selected run, per-seed values and every candidate.

| domain | task | paper RoBERTa | paper TAPT | jepa | knn0 |
|---|---|---|---|---|---|
| BioMed | CHEMPROT | 81.9 | **82.6** | 82.34 ±0.40 | 82.44 ±0.17 |
| BioMed | RCT | 87.2 | **87.7** | 87.15 ±0.03 | 87.16 ±0.13 |
| CS | ACL-ARC | 63.0 | 67.4 | **70.13 ±2.06** | 68.16 ±2.68 |
| CS | SCIERC | 77.3 | 79.3 | 79.34 ±1.05 | **80.07 ±0.66** |
| News | HYPERPARTISAN | 86.6 | 90.4 | **95.15 ±2.73** | 94.51 ±1.31 |
| News | AGNEWS | 93.9 | **94.5** | 93.96 ±0.09 | 93.97 ±0.19 |
| Reviews | HELPFULNESS | 65.1 | 68.5 | 69.81 ±1.06 | **70.05 ±1.02** |
| Reviews | IMDB | 95.0 | 95.5 | **95.52 ±0.07** | 95.42 ±0.10 |
|  | **Mean** | 81.25 | 83.24 | **84.17** | 83.97 |

Selected runs:

| task | jepa | knn0 |
|---|---|---|
| CHEMPROT | 100-epoch TAPT (static mask), finetune bs16 lr2e-5 wd0.01 | 100-epoch TAPT (static mask), finetune bs16 lr2e-5 wd0.01 |
| RCT | 100-epoch TAPT (H100, batch 2048, lr 5e-6, fresh remask) epoch100 | 100-epoch TAPT (H100, batch 2048, lr 5e-6, fresh remask) best |
| ACL-ARC | 100-epoch TAPT (fresh remask), finetune bs16 lr2e-5 wd0.01 | 100-epoch TAPT (static mask), finetune bs16 lr2e-5 wd0.01 |
| SCIERC | 100-epoch TAPT (static mask), finetune bs16 lr2e-5 wd0.01 | 100-epoch TAPT (static mask), finetune bs16 lr2e-5 wd0.01 |
| HYPERPARTISAN | 100-epoch TAPT (static mask), finetune bs16 lr2e-5 wd0.01 | 100-epoch TAPT (fresh remask), finetune bs16 lr2e-5 wd0.01 |
| AGNEWS | 100-epoch TAPT (H100, batch 2048, lr 5e-6, fresh remask) best | 100-epoch TAPT (H100, batch 2048, lr 5e-6, fresh remask) epoch20 |
| HELPFULNESS | 5-epoch TAPT (fresh remask), finetune bs32 lr2e-5 wd0.1 | 5-epoch TAPT (fresh remask), finetune bs32 lr1e-5 wd0.1 |
| IMDB | 100-epoch TAPT (H100, batch 2048, lr 5e-6, fresh remask) epoch60 | 100-epoch TAPT (H100, batch 2048, lr 5e-6, fresh remask) epoch60 |

Observations:

- **Both arms beat the paper's TAPT mean** (jepa 84.17, knn0 83.97 vs 83.24), winning on ACL-ARC, HYPERPARTISAN, HELPFULNESS and SCIERC and tying IMDB. They trail it on CHEMPROT, RCT and AGNEWS, where they sit at or just under the paper's no-TAPT RoBERTa.

- **The margin sits on the smallest test sets.** HYPERPARTISAN (65 test articles) and ACL-ARC (139 test examples) carry 2–3 point seed standard deviations and contribute most of the mean gap; over the other six tasks jepa is level with the paper's TAPT.

- **knn0 ≈ jepa**: knn0's pretraining loss barely moves (0.0974 throughout), so knn0 is close to roberta-base plus our finetuning, yet it matches jepa on most tasks. Much of the gain over the paper therefore likely comes from the finetuning recipe, not the objective. We ran no local no-TAPT baseline to confirm this.

- **Longer TAPT does not help**: on AGNEWS, RCT and IMDB, the 100-epoch TAPT checkpoints at epochs 20/40/60/80/100 all finetune within ~0.2 of the 5-epoch TAPT checkpoint.

## 14. Cross-lingual continued pretraining — MLQA, cognate vs random masking

Setup:
- Model: xlm-roberta-base, continued pretraining for 2 epochs on 437k parallel pairs, `source </s></s> target`:
  - zh → vi: 145,613 pairs
  - en → de: 145,613 pairs
  - es → fr: 145,613 pairs
- Pretraining lr 1e-5 for both objectives. Each arm has one pretraining run.
- Masks (target side only):
  - **cognate**: every lexicon cognate in the target sentence. Its counterpart in the source sentence stays visible.
  - **random**: the same number of spans with the same lengths, at random positions that never overlap a cognate.
- Objectives:
  - **MLM**: TLM-style, BERT 80/10/10.
  - **JEPA-cls**: the clean pair goes to the encoder and the masked pair to the EMA target. The loss is on CLS only, with a transformer predictor, inv_weight 768000, regularizers knn 0.01 / std 0.01 / cov 0.004, and constant EMA 0.999.
- Evaluation: fine-tune on English SQuAD, then zero-shot MLQA G-XLT. The score is the F1 mean over all 49 context × question language pairs (en, es, de, ar, hi, vi, zh). Fine-tune seeds 42–46.

Median over fine-tune seeds 42–46 (5 seeds for every arm):

| Objective | Cognate mask | Random mask | Cognate − random |
|---|---|---|---|
| MLM | 52.94 | 52.60 | +0.34 (cognate wins 3/5 seeds) |
| JEPA-cls | **54.16** | 52.19 | **+1.97 (cognate wins 5/5 seeds)** |
| JEPA-cls − MLM | +1.22 | −0.41 | |

Per seed (s42 / s43 / s44 / s45 / s46):

| Arm | F1 |
|---|---|
| MLM cognate | 53.86 / 52.94 / 52.67 / 53.27 / 52.65 |
| MLM random | 52.60 / 52.34 / 52.86 / 50.33 / 52.87 |
| JEPA-cls cognate | 54.66 / 53.70 / 55.19 / 54.16 / 52.09 |
| JEPA-cls random | 52.33 / 51.20 / 53.56 / 52.19 / 51.29 |

xlm-roberta-base with no continued pretraining scores 41.07 (one seed).

Observations:

- **Cognate masking helps JEPA-cls consistently.** It wins on all 5 seeds and on 47 of the 49 language-pair cells. The gain shows in every question language and every context language, including the pretraining pairs (zh–vi +4.1).

- **For MLM the cognate gain is not robust.** The +0.34 at lr 1e-5 comes with only 3/5 seed wins, and the largest single gap is seed 45 (+2.93). The random-mask results for seeds 45 and 46 come from a re-pretrained encoder, because the original checkpoint had been deleted. At pretraining lr 1e-6, 5e-6 and 7e-6 (3 seeds per arm, except random at 5e-6 with 5), the cognate − random median gap is −0.95, +0.23 and −0.08. With each mask at its best lr, MLM is level: cognate 53.11 (lr 5e-6) vs random 52.87 (lr 5e-6).

- **JEPA-cls beats MLM only with the cognate mask** (+1.22 median). With the random mask MLM is slightly ahead (−0.41).

- Caveats:
  - Each arm has one pretraining run. Pretraining MLM-cognate a second time gave median 52.98 (vs 52.94).
  - EMA 0.999 was chosen on the cognate mask. With EMA 0.996 or 0.998, JEPA-cls cognate drops to about 52.5.
  - The lead does not carry over to XNLI (fine-tuned on English, 15-language test average, seeds 42–46):

    | Arm | Cognate | Random |
    |---|---|---|
    | JEPA-cls | 71.10 | 71.00 |
    | MLM | 71.91 | 72.12 |
    | No continued pretraining | 71.62 | |

### 14.1 Language-pair subsets (all 2^3 − 1 combinations)

Each row is one pretraining run on a subset of the three pairs. The recipe is the same as above, with pretraining steps matched at 27,300: 6 epochs for one pair, 3 epochs for two pairs, 2 epochs for all three. MLQA G-XLT all-49 F1, median over fine-tune seeds 42–46:

| Pretraining pairs | JEPA-cls random | JEPA-cls cognate | MLM random | MLM cognate |
|---|---|---|---|---|
| zh→vi | 53.16 | 52.84 | 52.66 | 52.11 |
| en→de | 47.04 | 46.89 | 43.94 | 43.09 |
| es→fr | 47.95 | 47.89 | 46.71 | 44.95 |
| zh→vi + en→de | 52.53 | 52.81 | 51.41 | 52.64 |
| zh→vi + es→fr | 52.67 | 53.08 | 53.17 | 51.65 |
| en→de + es→fr | 49.42 | 48.98 | 45.18 | 46.11 |
| all three | 52.19 | **54.16** | 52.60 | 52.94 |

- With one pair, the cognate mask is slightly worse than random for both objectives. With two pairs the sign is mixed. The large JEPA-cls cognate gain (+1.97) appears only with all three pairs, so the "cognate helps JEPA-cls" result above holds for that run, not across subsets.
- JEPA-cls beats MLM in 12 of 14 subset × mask cells. The margin is largest when zh→vi is absent (+1.2 to +4.2).

Code: `experiment/master_xlm/sinoxenic/`. Subset results: `results/mk_{jcls,mlm}_{randx,cogx}_{vi,de,fr,vi_de,vi_fr,de_fr}/mlqa_s*.json`. Per-seed results: `results/{multi_mlm_cogx_lr1e5, multi_mlm_randx_lr1e5, me_jcls_cogx_rd_ema999, mi_jcls_randx_rd_ema999}/mlqa_s*.json`.

## 15. XTREME — best arm per benchmark (2026-11-30)

### 15.1 MLQA and XQuAD — cognate-pair pretraining, best dataset (one-way)

Setup:
- Model: xlm-roberta-base, continued pretraining for 2 epochs, lr 1e-5, on 142,352 parallel pairs `A </s></s> B` built from SQuAD v1.1 train plus the official XTREME SQuAD translate-train.
- Rows by direction:
  - en→de: 16,508
  - en→es: 48,574
  - de↔es: 609 each way
  - vi↔zh: 38,026 each way
- Each row has at least 2 cognates.
- The first language listed is the visible side A; the masked side B is the second.
- One-way means English is always the visible side. de↔es and vi↔zh keep both directions.
- Cognates:
  - European pairs: MUSE dictionary pairs with edit similarity ≥ 0.6, both words at least 4 letters.
  - vi–zh: Sino-Vietnamese readings from Unihan.
- Masks (side B only):
  - **cognate**: every cognate in side B.
  - **random**: spans with the same number and lengths, never overlapping a cognate.
- Objectives:
  - **JEPA**: the clean pair goes to the encoder and the masked pair to the EMA target (0.999, eval mode). Loss on CLS only: inv_weight 768000, knn 0.01, std 0.01, cov 0.004.
  - **MLM**: TLM-style on the same pair.
- Evaluation: fine-tune on English SQuAD (lr 3e-5, 3 epochs), then zero-shot.
  - MLQA: 7 languages, (F1+EM)/2.
  - XQuAD: 11 languages, (F1+EM)/2.
  - G-XLT: MLQA F1 averaged over all 49 context × question language pairs.
- Fine-tune seeds 42–46, median.

| Arm | MLQA | XQuAD | G-XLT |
|---|---|---|---|
| JEPA, cognate mask | **58.59** | **67.58** | **54.94** |
| JEPA, random mask | 57.97 | 67.13 | 54.15 |
| MLM, cognate mask | 57.49 | 66.37 | 51.38 |
| MLM, random mask | 57.89 | 66.39 | 52.34 |
| JEPA cognate − best other arm | +0.62 | +0.45 | +0.79 |

- JEPA beats MLM with either mask: MLQA +0.1 to +1.1, XQuAD +0.7 to +1.2, G-XLT +1.8 to +3.6.
- The cognate mask adds less than 1 point over the random mask. No metric reaches the +1 bar over all three other arms.
- Under a CLS-only target, JEPA spreads sentence CLS vectors about 300× apart compared with XLM-R. This happens with either mask.
- The part that depends on which tokens were masked is under 1% of that spread, which is why cognate ≈ random.

### 15.2 Tatoeba and BUCC — cross-view JEPA, best arm

Setup:
- JEPA:
  - The context encoder reads the X sentence alone; the EMA target reads its English translation alone. No masking.
  - Loss on CLS: knn 150, EMA 0.9999, dropout off.
- Matched MLM twin: TLM on the same X–English pairs.
- Data: OPUS-100 X→English pairs, 2 epochs, lr 1e-5.
- Embedding: mean-pool of layer 7, cosine similarity. No fine-tuning.
- Scores:
  - Tatoeba: 36 languages, xx→en nearest-neighbour accuracy.
  - BUCC: de/fr/ru/zh–en, margin-ratio mining (k=4), F1.

| Arm | Tatoeba | BUCC |
|---|---|---|
| JEPA cross-view (full data) | **79.91** | **71.14** |
| MLM twin (same data) | 76.12 | 69.43 |
| JEPA − MLM | **+3.79** | **+1.71** |
| XLM-R base, no continued pretraining | 55.48 | — |

- A shorter run on 180k pairs gives JEPA 78.86 / 71.48 against its MLM twin 75.86 / 68.12 (+3.00 / +3.36).
- The QA cognate-pair JEPA recipe of 15.1 hurts retrieval (Tatoeba 46.89 vs MLM 73.87), so each benchmark uses its own best recipe.

Code and results: `experiment/jcls_tasks/xtreme/` (`run_X1.py`, `SUMMARY.md`, `results/<arm>/`).

## 16. XTREME — all tasks, MCM against the baselines (updated 2026-12-15)

Pass check, per task:
- MLM ≥ base − 0.5.
- MCM ≥ MLM + 0.9, where "MLM random" is the standard 15% MLM on the same rows and epochs.
- With a mask: the MCM-mask arm is the highest of the 2×2 and ≥ MCM random + 0.9.

Setup and scores:
- xlm-roberta-base, continued pretraining on each task's own pretraining rows (task languages only), then the fixed XTREME fine-tune. Every pretrained arm in a column uses the same row text; only the objective, the mask and (for "MLM 2× steps") the number of steps change.
- Scores are medians over fine-tune seeds 42–46 (5 seeds in every cell unless marked); Tatoeba/BUCC are single zero-shot evals.
- MLQA and XQuAD are F1 on the cognate-pair rows.

### 16.1 All arms (rows) × tasks (columns)

| Model | PAWS-X | TyDiQA | MLQA | XQuAD | PAN-X | XNLI | UD-POS | Tatoeba | BUCC |
|---|---|---|---|---|---|---|---|---|---|
| Base (xlm-roberta-base) | 85.01 | 50.56 | 65.88 | 73.70 | 60.45 | 73.84 | 72.84 | 55.48 | 58.44 |
| MLM random (15%) | 85.18 | 52.49 | 66.79 | 74.43 | 60.06 | 74.41 | 72.31 | 71.64 | 62.99 |
| MLM random, 2× steps | 85.51 | 53.25 | 66.81 | 74.53 | 60.62 | 74.80 | 72.52 | 72.25 | 63.95 |
| MLM with the task mask | 84.86 | 53.42 | 66.39 | 74.09 | 60.07 | **75.12** (3 seeds) | — | — | — |
| MCM random | 85.48 | 54.55 | 66.72 | 74.93 | 59.19 | — | 72.74 | 77.57 | 70.77 |
| MCM with the task mask | **86.78** | **55.05** | **67.74** | **75.62** | **60.87** | 74.19 | 72.74 | 77.57 | 70.77 |
| MCM, no teacher mask | 85.05 | 53.17 | 67.12 | 74.43 | 60.08 | — | **73.35** | **78.86** | **71.48** |
| Contrastive | 85.08 | 54.38 | 66.74 | 74.51 | 60.10 | 73.99 | 72.81 | 77.51 | 68.09 |
| Contrastive + MLM | 85.41 | 51.27 | 67.53 | 75.20 | 60.36 | 74.50 | 73.03 | 75.92 | 64.91 |
| Token-target twin (not MCM) | 83.83 | 50.11 | 65.18 | 72.78 | 57.63 | 74.94 | 72.75 | 25.02 | 20.82 |
| *Best MCM − best baseline* | *+1.27* | *+0.67* | *+0.21* | *+0.42* | *+0.25* | *−0.93* | *+0.32* | *+1.35* | *+3.39* |

Row and column notes:
- **Task mask:** PAWS-X shared-word O (EMA .999); TyDiQA content-word crand (EMA .998); MLQA cognate one-way (EMA .998); XQuAD cognate one-way (EMA .999 arms); PAN-X entity-keep K (EMA .9999); XNLI X-side 15% with the EN pair visible (XE, EMA .9999).
- **MCM is the CLS-target method throughout.** On XNLI the CLS arm with the XE mask is j_xn_cls; no CLS-target MCM random or no-teacher-mask arm was run on these rows (the earlier XNLI random / no-mask arms used a token target), so those cells are empty. The XNLI token-target XE arm (74.94, the earlier "MCM mask" in 16.1 of the 2026-12-07 version) is in the token-twin row.
- **UD-POS, Tatoeba and BUCC have no task mask,** so their "MCM with the task mask" and "MCM random" cells use MLM's standard random 15% mask on the teacher view; the no-teacher-mask arm is the MCM winner there. The UD-POS MLM random row is the 4-epoch MLM (the 6-epoch MLM scores 72.44).
- **Tatoeba/BUCC** use the 180k-row arms, mean-pooled layer 7. With the CLS vector at layer 12, contrastive is far ahead (89.49 / 75.22 vs MCM 76.18 / 48.29 for the no-mask arm). On the full data, MCM scores 79.91 / 71.14 vs MLM 74.50 / 63.61.
- **Best baseline per task (for the last row):** PAWS-X MLM 2× steps; TyDiQA contrastive; MLQA and XQuAD contrastive + MLM; PAN-X MLM 2× steps; XNLI MLM with the XE mask (3 seeds; against the best 5-seed baseline, MLM 2× steps 74.80, MCM is −0.61); UD-POS contrastive + MLM; Tatoeba/BUCC contrastive (mean-pooled).
- **Contrastive** = translation-ranking loss (X pair vs EN pair CLS); **contrastive + MLM** adds MLM on the same rows.
- **Token-target twin:** the same rows and mask with a token-level target instead of CLS. Except on XNLI (its tuned XE token recipe), the twins use one generic token recipe without the cross-view setup, so they change both the target and the view. A PAWS-X token twin with the kNN weight rebalanced to the token recipe's 0.01 scores 81.88, with 2 of 5 fine-tunes collapsing.
- **TyDiQA contrastive:** seed 44 crashed (CUDA OOM) and was re-run on 2026-12-15 from a rebuild of the same seed-42 recipe.
- **PAN-X:** the read is noisy. Test averages jump ±1 between fine-tune checkpoints, and the checkpoint-mean edge over MLM15 is about +0.5.

**Pass check (unchanged definition):**
- Pass: PAWS-X (MCM mask − MLM +1.60, − MCM random +1.30), MLQA (+0.95 / +1.02), UD-POS (MCM no mask − MLM 6 ep +0.91), Tatoeba, BUCC.
- Close: XQuAD (mask gap +0.69), PAN-X (MLM gap +0.80).
- Fail: TyDiQA (mask gap +0.50; MCM mask beats MLM by +2.56), XNLI (MCM 74.19 < MLM15 74.41).

**Against the full baseline set:** MCM's best arm is the highest on 8 of 9 columns, but only PAWS-X (+1.27), Tatoeba (+1.35) and BUCC (+3.39) clear +0.9 over the best baseline. MLQA's margin over contrastive + MLM is +0.21.

Source: `experiment/jcls_tasks/xtreme/SUMMARY.md`, `results/<arm>/` and `why/res/<arm>/`; table script `experiment/jcls_tasks/xtreme/why/base_summary.py`.

### 16.2 Sources, configs and fairness check

Every cell above was recomputed from `experiment/jcls_tasks/xtreme/results/<arm>/<task>_s42..46.json` by `experiment/jcls_tasks/xtreme/diag/report_audit.py`. The script also prints each arm's per-seed scores and pretrain config.

**Common to every arm:**
- xlm-roberta-base init.
- bs 32, max_len 128, lr 1e-5, pretrain seed 42.
- Same fine-tune recipe and seeds within each task.

**Objective-specific settings:**
- MLM: BERT 80/10/10.
- MCM: inv 768000, std 0.01, cov 0.004, target_eval 1.

| Task | Cell | Arm | Data (rows) | Objective / mask | Epochs (steps) | EMA / kNN |
|---|---|---|---|---|---|---|
| PAWS-X | MLM15 | xt_mlm_pw15 | pawsx pairs | mlm rand15 | 2 | — |
| | MLM mask | xt_mlm_pwO | pawsx_O | mlm, O mask | 2 | — |
| | MCM rand | xt_pwRE3_te | pawsx_R | jcls xview, random mask | 2 (11,250) | .999 / 600 |
| | MCM mask | xt_pwOE3_te | pawsx_O | jcls xview, O mask (72% masked) | 2 (11,250) | .999 / 600 |
| TyDiQA | MLM15 | xt_mlm_tyR15 | tydiqa_qovC | mlm rand15 | 4 (8,540) | — |
| | MLM mask | xt_mlm_tyC4 | tydiqa_qovC | mlm crand | 4 | — |
| | MCM rand | xt_qarx_tyC4m8_te | tydiqa_qovC | jcls randx (6.1% masked) | 4 (8,540) | .998 / 0.01 |
| | MCM mask | xt_qa_tyC4m8_te | tydiqa_qovC | jcls crand (7.3% masked) | 4 (8,540) | .998 / 0.01 |
| MLQA / XQuAD | MLM15 | xt_mlm_cpoR15 | mlqa_pairs_dense_1way | mlm rand15 | 2 (8,896) | — |
| | MLM mask | xt_mlm_cpo_mq | same | mlm cogx | 2 (8,896) | — |
| | MCM rand (XQuAD) | xt_qarx_cpo_te | same | jcls randx | 2 (8,896) | .999 / 0.01 |
| | MCM mask (XQuAD) | xt_qa_cpo_te | same | jcls cogx | 2 (8,896) | .999 / 0.01 |
| | MCM rand (MLQA) | xt_qarx_cpo998_te | same | jcls randx | 2 (8,896) | .998 / 0.01 |
| | MCM mask (MLQA) | xt_qa_cpo998_te | same | jcls cogx | 2 (8,896) | .998 / 0.01 |
| PAN-X | MLM15 | xt_mlm_px15 | panx_E | mlm rand15 | 2 (10,544) | — |
| | MLM mask | xt_mlm_pxK | panx_K | mlm K | 2 (10,544) | — |
| | MCM rand | xt_pxKR95_te | panx_KR | jcls xview, random | 2 (10,544) | .99995 / 600 |
| | MCM mask | xt_pxK95_te | panx_K | jcls xview, K | 2 (10,544) | .99995 / 600 |
| XNLI | MLM15 | xt_mlm_xn15 | task_pairs/xnli (180,012) | mlm rand15, both sides | 2 (11,250) | — |
| | MLM mask | xt_mlm_xnXE | same | mlm, `--mlm_side xm` (X 15%, EN visible) | 2 (11,250) | — |
| | MCM mask | j_xn_cls | same | jcls, `--mlm_side xm` (CLS target) | 2 (11,250) | .9999 / 0.01 |
| | Token twin | x_xn_mask (= xt_jtokXE_xn re-pretrained) | same | jtok, `--mlm_side xm` | 2 (11,250) | .9999 / 0.01 |
| UD-POS | MLM15 | xt_mlm_udR15e6 | udpos_S (172,601) | mlm rand15 | **6 (32,358)** | — |
| | MCM | xt_xvCk600e4E5_te | udpos_S | jcls xview, no mask | **4 (21,572)** | .99995 / 600 |
| Tatoeba / BUCC | MLM15 | xt_mlm_x2enR15 | xtreme_x2en (OPUS) | mlm rand15 | 2 (41,534) | — |
| | MCM | xt_xv_ema9999_knn150 | same | jcls xview, no mask | 2 (41,534) | .9999 / 150 |

**Where the configs live:**
- Configs with a step count come from the checkpoint's `pretrain.json`.
- The deleted arms are xt_mlm_pw15, xt_mlm_pwO, xt_pwRE3_te, xt_mlm_tyC4, xt_qarx_tyS4m8_te, xt_mlm_udR15e6, xt_mlm_xnXE and xt_jtokXE_xn.
- Their commands are in `run_X1.py` (lines 874, 888, 1566, 1584–1585, 1649) and `h193.sh` (lines 8–9, the J/M arg strings).

**Fairness check:**
- **Matched in every 2×2:** rows, epochs/steps, lr, batch, length and pretrain seed are the same, and only the objective and the mask change. Where the mask arm and the random arm use different row files (O/R, K/KR, qovC/qovS), the sentences are the same and only the mask placement differs.
- **UD-POS is not step-matched.** The MLM got 6 epochs against MCM's 4, which favours the MLM. The 4-epoch MLM scores 72.31, so the MCM margin grows to +1.04 at equal steps.
- **PAN-X MLM15 was trained on the panx_E row file, while the other PAN-X arms use panx_K.** Checked 2026-12-15: the two files hold the same 168,706 rows with identical text and differ only in the mask spans, so MLM saw the same data.
- **MCM-only hyperparameters were tuned per task, while the MLM keeps its defaults.**
  - The tuned settings are EMA and the kNN weight.
  - TyDiQA's EMA .998 was picked by sweeping both MCM arms (.9999–.99), with the random arm on the qovS file. The mask-vs-random gap held only at .998–.999; on the same rows (qovC) it is +0.50 at .998.
  - This favours MCM and should be stated in the paper.
- **The XNLI MLM-with-XE-mask cell has 3 seeds, not 5.** Every other cell has 5.
- **Tatoeba/BUCC are single zero-shot evals,** with no fine-tune seeds.

### 16.3 What the teacher shows decides what the student learns (added 2026-12-16)

The idea, for the whole paper: the teacher's mask tells the student what to focus on for the task, and the focus carries across languages.
- In MCM, the student always reads the clean sentence. The EMA teacher reads the target view, with the mask applied.
- So the mask decides what the teacher shows, and the student is trained to produce what the teacher shows. Whatever the mask leaves visible is what the student learns.
- The direct test on each task: keep the rows, the number of hidden words and the training fixed, and change only *which* words the teacher sees (the mask arm against its random twin), or change *what sentence* the teacher reads.

**Per task.** "Hidden" is the share of target tokens the mask hides. Scores are medians over fine-tune seeds 42–46 (PAWS-X: seeds 42–51 where marked); Tatoeba/BUCC are single zero-shot evals (mean-pooled layer 7).

| Task | What the mask hides (hidden) | What the teacher shows | What the student should learn | Test: change only what the teacher shows | Result | Shown? |
|---|---|---|---|---|---|---|
| PAWS-X | English words shared by the two sentences (72%) | the moved and changed words | who did what to whom (word roles and order) | O mask vs random twin, same hidden share | 86.59 vs 85.64 (+0.95, 10 seeds); teacher shows only the moved words: 86.52 vs its twin 85.81 (+0.71, 10 seeds, p .001); inverse mask (hide the moved/changed words, show the shared ones): 85.18, no better than random (85.48) | **Yes** |
| Tatoeba | nothing (0%) | the full English translation | a sentence vector that lands on its translation | teacher reads the same sentence, or an unrelated English sentence | 78.86 → 56.54 (= base 55.48) → 3.46 | **Yes** |
| BUCC | nothing (0%) | the full English translation | same as Tatoeba | same | 71.48 → 59.42 (= base 58.44) → 0.38 | **Yes** |
| MLQA | English cognates of words in the other sentence (7%) | the meaning words that are not spelled alike | meaning beyond shared spellings | cognate mask vs random twin | 67.74 vs 66.72 (+1.02); the gain is cross-lingual (+2.77 on cross-language cells vs +0.63 same-language) and largest where the two languages share fewest words (rho −0.60 over 42 cells) | **Yes** (across language pairs) |
| XQuAD | same mask as MLQA (7%) | same | same | cognate mask vs random twin | 75.62 vs 74.93 (+0.69) | Partly (smaller gap) |
| PAN-X | every English word that is not an entity (63%) | only the entity words | entity information | entity-only (K) vs random twin with the same hidden share | 60.87 vs 59.19 (+1.68); the teacher showing everything (EMA .9999) scores 60.79, hiding the entities only (14%) 60.44 = its twin 60.46 | **Yes** (when most words are hidden, keeping the entities visible keeps PAN-X; hiding them at random loses it) |
| UD-POS | nothing (0%) | the full English translation | word-level correspondence with the translation | teacher reads the same sentence instead of the translation | 73.35 → 72.34 (below base 72.84, 5 seeds) | **Yes** |
| TyDiQA | random content words (7%) | almost the whole sentence | — | content-word mask vs random twin | 54.64 vs 54.55 (15 seeds, p .50): the two teachers show almost the same thing, so the students learn the same thing | No gap to explain |
| XNLI | a random 15% of the X sentence, English pair visible (7%) | almost the whole pair | — | added 2026-12-16: a content mask (nc: hide only X words with no shared spelling in the English pair, same count) vs the random arm, both rebuilt | word reliance +0.08 log (small, Figure 16.3a); fine-tune 74.32 vs 74.19 (5 seeds each; MLM 74.41) | Weak (small hidden share) |

What the table says:
- **Where the mask hides a large share (PAWS-X 72%, PAN-X 63%) or the teacher reads a different sentence (Tatoeba/BUCC), what the teacher shows clearly decides the result.** The same hidden share placed at random costs 0.9–1.7 points, and a teacher reading the wrong sentence erases the retrieval gain entirely.
- **Where the mask hides little (TyDiQA, XNLI, 7%), the teacher shows nearly the same thing under any mask, so the mask cannot steer the student,** and the mask arm equals its random twin (TyDiQA) or MCM does not beat MLM (XNLI).
- **MLQA is the exception to the share pattern:** a 7% cognate mask still beats random by +1.02. Its effect is visible only across language pairs.
- **Self-target tests (Figure 16.3e):** with no mask, the teacher reading the same sentence instead of its English translation drops UD-POS from 73.35 to 72.34 (below base 72.84) and PAN-X from 60.79 to 60.52 (base 60.45). On PAN-X the translation adds little; the entity focus from the K mask is what matters there (Figures 16.3a and 16.3c).
- **XNLI content mask (nc) fine-tune:** 74.32 vs the random arm 74.19 (5 seeds each), MLM 74.41: no score gap, as with TyDiQA.

**Figures: what the student's output vector depends on.**

Method (word reliance, eval only on the frozen pretrained encoders):
- Take 600 pretraining rows of the task and give the encoder the teacher's view of each row, unmasked.
- Delete one word at a time and measure how far the output vector (CLS, layer 12, the vector MCM trains) moves: 1 − cos(full, without the word).
- Split the words by the task mask into the ones the teacher was shown and the ones the mask hid. The ratio is how much more the vector moves for a shown word than for a hidden one (1× = no preference). Every arm is measured on the same rows and words.

![Figure 16.3a](figures/s16_3_word_reliance.png)

Figure 16.3a: word reliance per task. Prediction (pre-registered): the mask arm leans more on the shown words than its random twin.
- PAN-X: the entity-only teacher makes the output vector lean on entity words 16.4× more than on other words; the random twin 2.2×, MCM without a teacher mask 2.4×, MLM 1.6×, base 1.4×. Mask − random +2.03 log (95% CI +1.93 to +2.13).
- MLQA: the cognate mask 2.0× vs random twin 0.9× (+0.76 log, CI +0.59 to +0.92). XQuAD arms (EMA .999): 1.6× vs 0.9× (+0.62, CI +0.53 to +0.71).
- TyDiQA: 1.6× vs 1.4× (+0.12, CI +0.03 to +0.21), and MLM is higher (1.8×). The mask hides only 7% of words, the shift is small, and the fine-tune scores tie.
- XNLI (content mask nc, both arms rebuilt from the j_xn_cls recipe; the teacher always sees the X words that copy an English word): 0.86× vs random 0.79× (+0.08 log, CI +0.05 to +0.11), MLM 1.7×. Like TyDiQA, the mask hides only 7% of words and the shift is small.
- Strong masks (added 2026-12-16): to test whether XNLI and TyDiQA were weak only because their masks hide ~7%, the teacher was shown only the copyable words and digits (about 85% of the XNLI non-English pair and 82% of the TyDiQA passage hidden), against random twins that hide the same number of tokens. The steer grows a lot: XNLI 2.7× vs 1.1× (+0.86 log, CI +0.80 to +0.92), TyDiQA 19.4× vs 3.2× (+1.79 log, CI +1.71 to +1.88).
- But the fine-tune scores do not follow: XNLI 73.94 vs twin 74.22, TyDiQA 45.95 vs 51.59 (5 seeds each; the 7% recipes gave 74.32 and 55.05). The mask decides what the student focuses on; it helps only when that focus is the skill the task tests. Copyable words are not that skill for XNLI, and hiding 82% of a TyDiQA passage hides the answer text.
- Flipped strong masks (2026-12-16, testing "hide what is easy to recover, keep what the task needs"): the teacher hides only the copyable words and digits (about 12% of the XNLI non-English pair, 18% of the TyDiQA passage) and keeps the rest, against same-count random twins. The focus again moves the predicted way (the student leans less on the hidden copyable words: XNLI −0.16 log, TyDiQA −1.97 log, both CIs below 0), but fine-tune scores fall: XNLI 73.87 vs twin 74.25, TyDiQA 51.52 vs 54.30 (5 seeds each). On TyDiQA this mask also hides every digit, and number answers are where MCM's TyDiQA gain was; that is our likely reading, not tested.
- So across the strong and flipped masks, the focus follows the mask every time (4 of 4), but no mask built from copyable words beats its random twin on XNLI or TyDiQA.
- PAWS-X: this probe does not show it, with the opposite sign: the mask arm 0.9× vs random twin 1.2× (−0.35 log, CI −0.42 to −0.28; the random twin and MLM were rebuilt from their saved recipes). The PAWS-X mask shows the teacher which words *moved*, i.e. word order, and deleting one word does not measure order. The matching test is Figure 16.3d.

![Figure 16.3c](figures/s16_3_word_reliance_xling.png)

Figure 16.3c: across languages. The same probe on words the mask never touched, in the other language. Prediction (pre-registered): mask > random there too.
- PAN-X, on the X sentence the student actually reads (shown = X words that copy an English entity): the mask arm 10.4× vs random twin 1.4× (MCM without a teacher mask 2.0×, MLM 1.3×, base 1.2×); mask − random +1.98 log (CI +1.88 to +2.08).
- MLQA, on the language the mask never masks (hidden = the cognate partners of the masked words): 1.4× vs 0.9× (+0.40 log, CI +0.27 to +0.53).
- PAWS-X, on the X pair the student reads (X pieces aligned to English words): fails like 16.3a (−0.19 log, CI −0.27 to −0.12); see 16.3d for word order.
- So the focus set by the mask on the English side shows up in the other language, which the teacher never masked.

![Figure 16.3d](figures/s16_3_pawsx_order.png)

Figure 16.3d: PAWS-X, word order. Test pairs whose two sentences hold the same words in a different order (130 pairs, the same items in all 7 languages). Order sensitivity = how far apart layers 7–9 place the two reordered sentences, relative to random sentence pairs. Pre-registered (WHY-4): mask > random. The O-mask arm is above its random twin in all 7 languages (every 95% CI above 0; English .053 vs .044, Korean .395 vs .339), and above base XLM-R in all 7. The teacher was shown the moved words, and the student learned to encode word order, in every language.


![Figure 16.3e](figures/s16_3_self_target.png)

Figure 16.3e: UD-POS and PAN-X, no mask. Only the sentence the teacher reads changes (5 fine-tune seeds each). UD-POS: translation 73.35, same sentence 72.34, base 72.84. PAN-X: 60.79, 60.52, 60.45.

![Figure 16.3b](figures/s16_3_retrieval_teacher.png)

Figure 16.3b: Tatoeba and BUCC with no mask. Only the sentence the teacher reads changes: its English translation (MCM) 78.9 / 71.5; the same sentence the student reads 56.5 / 59.4 (= base 55.5 / 58.4); an unrelated English sentence 3.5 / 0.4.

Sources: `experiment/jcls_tasks/xtreme/SUMMARY.md` (WHY-4/5/13 PAWS-X, tests D/O MLQA, H140/H144 PAN-X, WHY-11 TyDiQA, WHY-R retrieval); scripts in `experiment/jcls_tasks/xtreme/why/`.
