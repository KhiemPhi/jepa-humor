# Data contamination audit (Mission B)

Second version, 2026-12-16, against `e0ae6f6`. B5, B6, B7, B15 and the row overlaps were redone on the second rebuild of the pretraining rows; the other findings do not depend on it. Full numbers: [`contamination_results.json`](contamination_results.json).

```bash
HF_HOME=$HOME/research/cache/huggingface ~/venvs/research/bin/python -I audit/contamination_audit.py
```

**Method.** Counts are unique evaluation items also found in the training or selection data. *Exact* ignores case, spacing and punctuation. *Near* means character 5-gram Jaccard of at least 0.8, found by MinHash and then confirmed exactly. Checks marked "-" were exact-only because of size. Translated duplicates were checked through shared example IDs and, in B15 to B18, with multilingual embeddings.

**Important limit.** The original pretraining row files are not in the repo. All row results use my reconstructions, which were fitted to the documented row counts and mask rates (see [`DATASET_SOURCES.md`](DATASET_SOURCES.md)).

## Critical

**B1. TAPT test sets contain training examples with their labels (verified).**

| Task | Test rows identical to a train row, label included | Dev rows |
|---|---|---|
| HYPERPARTISAN | **51 of 65 (78%)** | 0 of 64 |
| ACL-ARC (`citation_intent`) | **47 of 139 (34%)** | 42 of 114 |
| AGNEWS | 2.5% of unique test items | 2.7% |
| Others | 0.8% or less | 0.8% or less |

This is in the public Don't Stop Pretraining files, so the paper's own scores on these files share the problem. These two tasks carry most of our claimed gain: JEPA beats the paper's TAPT by 0.94 on average over eight tasks (`REPORT:522-560`), but by about 0.00 over the other six.

**B2. Reported GLUE, AdvGLUE and TAPT numbers were chosen using test results (documented and verified).**
- `REPORT:38`: each statistic comes from whichever run maximises that statistic, including the AdvGLUE test statistics. So even "med-test@val" picks its run on test.
- `final/README.md:75` and `REPORT:526`: TAPT cells are the best finished run by test F1.

**B3. Model selection reads test data in code (verified).**
- `finetune.py:916-920` tracks the best epoch by test accuracy, and `finetune.py:999-1001` prefers it over the best validation epoch whenever a test set exists.
- `finetune_xlm.py:459-468` early-stops on mean XQuAD F1, the reported metric. XQuAD is also wholly contained in SQuAD dev (240/240 contexts, 1,185/1,185 questions), so `squad_en_dev` is not an independent check.

**B4. The MCM EMA value was picked on the evaluation being reported (documented).** `WHY_EXPERIMENTS.md:37` lists five EMA values on MLQA with gaps from -0.13 to +1.02, and .998 is the largest. TyDiQA gaps run from -1.62 to +1.34 (`h_parse.py:8`). TyDiQA-GoldP has no separate test split here, so its dev set is both tuning and test. `REPORT:608` says EMA .999 was chosen on the cognate arm and then applied to both arms, which favours that arm.

**B5. Resolved: the MLQA rows come from SQuAD train (documented in the new commit).** They pair aligned context sentences from SQuAD train with XTREME's machine translations, so they are not taken from MLQA. In my rebuild, 710 of 173,720 unique MLQA test sentences (0.4%) still appear exactly. The cleaned file drops 1,424 rows that overlap MLQA or XQuAD, exactly or nearly.

## Major

**B6. TyDiQA train and dev overlap, but fine-tuning does not see it (verified). Corrected.** Across all languages, the public split shares 253 of 4,059 dev passages (6.2%), 78 of 4,626 questions (1.7%) and 43 question-answer pairs (0.9%). My first version said fine-tuning saw this. It does not: `xtreme_ft.py` trains on English rows only, and those share no exact question or passage with dev and one near-duplicate question. The overlap reaches the models through pretraining: 52 dev questions and 411 dev passage sentences are in the rebuilt rows exactly. Both arms see the same rows.

**B7. Withdrawn: TyDiQA pretraining rows do not use the gold answer.** I had taken the recipe from the probe builder. The rows pair a question with every passage sentence that shares a word with it; 25,201 of 68,627 happen to contain the answer.

**B8. MLQA cells are parallel copies (verified).** Every non-English MLQA test question has its English twin in the test set. `de_mq_where.py:19` bootstraps over the 49 cells as if independent, so its intervals are too narrow.

**B9. BEIR checkpoint choice used BEIR (documented).** `ckpt2` is defined as the best small-BEIR checkpoint (`REPORT:257`) and is then reported on BEIR. `ckpt39`, the final epoch, is not affected.

**B10. Wikipedia pretraining text overlaps MLQA passages (verified).** With the 10,000-article cap, exact MLQA test context sentences found in the pretraining text are 22.8% for vi, 19.0% for ar, 13.2% for hi and 3.6 to 6.4% for en, es, de and zh. This is passage overlap without questions or answers. It applies to the Wikipedia-pretrained XLM-R runs, not the MCM pairs, and differs by language, so per-language comparisons need care.

## Minor

- **B11.** SQuAD train shares 2.3% of MLQA English test context sentences exactly (2.8% with near-duplicates) and 10 of 11,577 questions.
- **B12.** The "held-out" MLQA probe rows (`mq_xnli_rows`) are drawn from the XNLI pair file itself (`build_heldout.py:46`). They are held out for the MLQA encoders, but not for the section 14 encoders if those used the same file.
- **B13.** GLUE train vs dev: near-duplicates are 7.1% for QQP and 54 of 71 for WNLI, which is built from templates. Full-input exact overlap is 1.8% or less everywhere.
- **B14.** AdvGLUE is built from GLUE dev, which we use to pick epochs: 98 to 100% of its original sentences are in GLUE dev. This is by design of the benchmark, but 54.8% of the QQP originals also appear in QQP train.

## Added 2026-12-16: probe and translated overlap

```bash
HF_HOME=$HOME/research/cache/huggingface ~/venvs/research/bin/python -I audit/overlap_matrix.py   # about 13 minutes on the L4
```

Results: [`overlap_exact.json`](overlap_exact.json), [`overlap_probe_rows.json`](overlap_probe_rows.json), [`overlap_ids.json`](overlap_ids.json), [`overlap_xling.json`](overlap_xling.json), and every candidate pair in [`crosslingual_candidates.tsv`](crosslingual_candidates.tsv).

**B15. Major: neither probe set is fully held out (verified on rebuilt rows).**

| Probe | Trained on | Overlap |
|---|---|---|
| `ty_dev_rows` (3,482) | TyDiQA MCM rows | 258 rows (7.4%) share an exact question or sentence; 18 are whole-row copies |
| `mq_xnli_rows` (4,000) | XNLI MCM rows | **All 4,000** |
| `mq_xnli_rows` (4,000) | MLQA MCM rows | 0 whole rows |

The 258 IDs to drop are in `overlap_probe_rows.json`. Two replacement XNLI probes are described under "Cleaned files".

**B16. Major: TyDiQA dev also overlaps train through translation (estimate).** 573 of 5,064 dev questions (11.3%) have a close match in *another* language in train. In a hand-read random sample of 40, about 21 were the same question, for example "When was Johann Sebastian Bach born?" in Finnish and Indonesian. The rest only share a template. That implies roughly **200 to 390 dev questions (4 to 8%)** on top of the 1.5% exact overlap. The method finds only about 60% of known MLQA translations, so the true figure may be higher. The passages are in different languages, so this is question and fact overlap, not copied answers. Both arms see it through pretraining. The English fine-tuning rows alone have 59 candidates (1.2%), before allowing for lookalikes.

**B17. Minor: 7 TyDiQA examples are in both train and dev** with the same ID, question and passage. Four of them are in the MCM rows.

**B18. Minor: translated overlap elsewhere is small.** Candidates are upper bounds, because many are lookalikes.

| Train -> evaluation | Cross-language candidates | Sample reading |
|---|---|---|
| TyDiQA train -> MLQA test | 589 of 41,823 (1.4%) | Under half real |
| SQuAD train -> MLQA test | 284 of 41,823 (0.7%) | Few real; mostly generic questions such as "When was it signed?" |
| SQuAD train -> XQuAD | 76 of 14,177 (0.5%) | One real question repeated across languages, the rest lookalikes |
| XNLI rows -> XNLI test | 1,278 of 99,698 (1.3%) | Many real, mostly short generic sentences; both sentences of a pair match for at most 18 of 5,010 examples |

XNLI and MLQA rows have no match above 2.6% with any downstream set, apart from the XNLI probe in B15.

## Cleaned files

Under `~/research/datasets/jepa-humor/rebuilt/clean/`. Built by `audit/build_clean_sets.py`, checked by `audit/verify_clean_sets.py`.

| File | Rows | Removed |
|---|---|---|
| `tydiqa_goldp_train.clean.jsonl` | 45,984 of 49,881 | Questions, passages and likely translated duplicates of dev |
| `tydiqa_qovC.xtreme_cog.jsonl` | 64,026 of 68,627 | Rows from removed questions, or sharing a sentence with dev or the probe |
| `mlqa_pairs_dense_1way.xtreme_cog.jsonl` | 141,889 of 143,313 | Rows overlapping MLQA dev, MLQA test or XQuAD |
| `mq_xnli_heldout_human.jsonl` | 1,767 | New probe from human-translated XNLI dev. Safe for any encoder |
| `mq_xnli_heldout_mt.jsonl` | 4,000 | New probe from unused MNLI translations. Only for encoders trained on the rebuilt pairs |

Two limits: 163 TyDiQA dev sentences still have a near-duplicate in the cleaned rows (those I read were Telugu village boilerplate with different numbers), and the translated-duplicate filter finds about 84% of known translations.

## Informational: checks that came back clean

- MNLI translations vs XNLI test (en, zh, vi, de, es, fr): at most 0.8% of sentences and at most 1 premise-hypothesis pair per language.
- MLQA dev vs test: no exact shared passages and at most 2 questions per language.
- DPR training questions vs BEIR test queries: at most 1.1% (NQ, 35 of 3,452 including near-duplicates).
- SQuAD train vs XQuAD: 1 question, 0 passages.

## Datasets

| Role | Data |
|---|---|
| Pretraining | TyDiQA-GoldP train rows; MLQA cognate rows (SQuAD train and its translations); XNLI-MT train pairs; Wikipedia 20231101 (11 languages); SQuAD contexts; GLUE, SuperGLUE, ANLI, SNLI, SWAG train; MS MARCO passages; DPR passages; TAPT task train text |
| Fine-tuning | SQuAD v1.1, TyDiQA-GoldP, GLUE, SuperGLUE, DPR question sets, TAPT tasks, MNLI |
| Dev | GLUE dev, SuperGLUE dev, TAPT dev. **None separate from the reported set** for TyDiQA, or documented for MLQA and XQuAD |
| Test | MLQA, XQuAD, TyDiQA dev, XNLI, AdvGLUE, BEIR, Rankify QA, TAPT test |

## Cannot be verified here

Whether the original TyDiQA, MLQA and XNLI rows equal the rebuilds; how many configurations were tried on MLQA and TyDiQA before the reported ones; translated duplicates below the B16 threshold; overlap between any test set and XLM-R's own CC100 pretraining data; Rankify's Wikipedia passages (not downloaded).
