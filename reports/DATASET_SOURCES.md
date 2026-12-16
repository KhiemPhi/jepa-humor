# Dataset sources and split construction

Frozen 2026-12-16. Exact split sizes: [`dataset_splits.json`](../audit/frozen/dataset_splits.json). File checksums: [`dataset_files.sha256`](../audit/frozen/dataset_files.sha256). URLs and Hugging Face revisions: `~/research/datasets/jepa-humor/MANIFEST.json`.

"Origin" describes how each public split was made, from general knowledge of the benchmark; cite the original paper before using it in the ACL text. Row counts, revisions and everything under "Rebuilt" were checked here.

## Rebuilt pretraining and probe files

None of these are the original files. Paths are under `~/research/datasets/jepa-humor/rebuilt/`.

| File | Rows | Original | Construction | Status |
|---|---|---|---|---|
| `v2/task_cog/tydiqa_qovC/xtreme_cog.jsonl` | 68,627 | 68,320 to 68,351 (from its step count) | TyDiQA-GoldP **train**, 8 languages without English. Question + each passage sentence that shares a word with it, at least 5 words, at most 30% masked | Fitted reconstruction |
| `v2/task_cog/mlqa_pairs_dense_1way/xtreme_cog.jsonl` | 143,313 | 142,352 | Aligned context sentences from SQuAD **train** and its XTREME translations, at least 2 cognates. en-de, en-es, de-es, zh-vi | Source documented, rules fitted. Language pairs are off by -7% to +15% |
| `v2/why_data/ty_dev_rows.jsonl` (probe) | 3,482 | 3,482 | Question + answer sentence from TyDiQA **dev** | Reconstruction, count matches |
| `sinoxenic/pairs_{vi,de,fr}.jsonl` and unions | 145,613 per pair | same | XNLI-MT (translated MultiNLI **train**) sentence pairs with a cognate | Source inferred, selection assumed |
| `why_data/mq_xnli_rows.jsonl` (probe) | 4,000 | 4,000 | First 4,000 shuffled rows of `pairs_vi_de`. **A subset of the pretraining file** | Superseded by the new probes |

Cleaned versions with evaluation overlap removed are in `clean/`; see the [contamination audit](DATA_CONTAMINATION_AUDIT.md). The Experiment 001 corpus is in `../exp001/`. The older `task_cog/` and `why_data/ty_dev_rows.jsonl` files are superseded and kept only for reference.

## Public datasets

| Dataset | Source | Splits held | Origin | Role here |
|---|---|---|---|---|
| TyDiQA-GoldP | HF `google/xtreme` `ec5f1f46` | 49,881 / 5,077 | Questions written separately in each language, not translated. No public test split here | Pretraining rows, fine-tuning, **reported on dev** |
| MLQA v1 | Meta, zip | dev and test, 7 x 7 languages | Passages mined from parallel Wikipedia sentences; English questions professionally translated. IDs are shared across languages | Reported |
| MLQA translate-train | Meta, tar | 6 languages, train + dev | Machine translation of SQuAD v1.1 | Superseded rows only |
| XTREME translate-train | Google, `xtreme_translations/SQuAD/translate-train` | 6 languages, train | Machine translation of SQuAD v1.1 | MLQA pretraining rows |
| SQuAD v1.1 | HF `rajpurkar/squad` `7b6d24c4` | 87,599 / 10,570 | Split by Wikipedia article | Fine-tuning |
| XQuAD | HF `google/xquad` `51adfef1` | 1,190 x 12 languages | Translated from 240 SQuAD **dev** paragraphs | Reported, and used for early stopping |
| XNLI 1.0 | Meta, zip | 37,350 / 75,150 rows (2,490 / 5,010 x 15 languages) | English examples professionally translated | Reported |
| XNLI-MT 1.0 | Meta, zip | 392,702 x 15 languages | Machine translation of MultiNLI train | Section 14 pretraining rows (inferred) |
| GLUE, SuperGLUE | HF `nyu-mll/glue` `bcdcba79`, `aps/super_glue` `3de24cf8` | per task | Official splits; test labels hidden | Fine-tuning, reported on dev |
| AdvGLUE | `src/jepa_humor/test_ann.json` in the repo; HF `AI-Secure/adv_glue` `e1abda02` (dev) | per task | Adversarial edits of GLUE dev | Reported |
| ANLI, SNLI, SWAG | HF `8e4813d8`, `cdb5c3d5`, `dc481483` | official | Official splits | Pretraining text |
| TAPT, 8 tasks | Allen AI, Don't Stop Pretraining | train / dev / test | Splits released with that paper | Pretraining, fine-tuning, reported |
| HoVer | GitHub `hover-nlp/hover` v1.1 | 18,171 / 4,000 / 4,000 | Official | Used only on the `HoVer` branch |
| BEIR, 15 sets | UKP, zips | corpus, queries, qrels | Official; MS MARCO is scored on dev | Reported |
| DPR question sets | Meta | train: NQ 58,880; Trivia 78,785; WebQ 2,474; TREC 1,125 | DPR release | Retriever training |
| MS MARCO passages | HF `Tevatron/msmarco-passage-corpus` `21a2e1a8` | 8,841,823 | Corpus, no split | Pretraining text |
| Wikipedia | HF `wikimedia/wikipedia` 20231101 | 1k / 2k / 4k / 10k articles x 11 languages | First N non-blank articles per language, as the repo's loader does. **Not a random sample** | Pretraining text |
| MUSE, Unihan | Meta; Unicode | word lists | No split | Cognate detection |

Not held: any original pretraining row file; the rows for PAWS-X, PAN-X, XNLI (`task_pairs/xnli`), UD-POS and OPUS; and DPR `psgs_w100`.

## Keeping it frozen

```bash
PY=~/venvs/research/bin/python
$PY -I audit/freeze_manifest.py --verify     # 867 files, 52.3 GB, about 5 minutes; exit 1 on any change
$PY -I audit/freeze_configs.py --check       # exit 1: 5 of 14 comparisons are not matched
```

Run training with `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`. Otherwise `load_dataset` can fetch a newer revision than the frozen one.
