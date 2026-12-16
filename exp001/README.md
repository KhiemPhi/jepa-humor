# Experiment 001: MLM vs MCM on TyDiQA

**Question.** With the same rows, masks, batches, initial model and schedule, does the MCM objective beat MLM on zero-shot TyDiQA question answering?

**Status (2026-12-16).** Corpus and configuration frozen, 100-step smoke test passed for both arms, full runs **not started**.

## Why this pair

Documented medians over five fine-tuning seeds (`REPORT_glue_beir_rankify.md` section 16.1). Both arms use the same task mask.

| Task | MLM | MCM | Gap | Usable now? |
|---|---|---|---|---|
| **TyDiQA** | 53.42 | 55.05 | **+1.63** | Yes: recipes match, rows can be rebuilt from public data |
| MLQA | 66.39 | 67.74 | +1.35 | Later: the row rebuild is less certain |
| XQuAD | 74.09 | 75.62 | +1.53 | Later: same MLQA rows |
| PAWS-X | 84.86 | 86.78 | +1.92 | No: rows missing, and the arms also differ in views and dropout |

Tatoeba and BUCC have larger gaps against standard MLM (+5.9 and +7.8), but their OPUS rows are not here and those arms are not matched.

## What differs between the arms

| | `mlm` (baseline) | `mcm` (proposed) |
|---|---|---|
| Student input | Content words corrupted 80/10/10 | Clean |
| Teacher | None | EMA .998, sees the content words masked |
| Loss | Predict the masked tokens | Match the teacher's CLS vector |
| Head | Pretrained XLM-R MLM head | New predictor |

The last three rows and the loss weights are part of the objective. Everything else is shared. The smoke test confirmed that both arms see identical batches and masks.

The baseline here is MLM with the **task mask**, because standard 15% random MLM would change the mask as well as the objective. Standard MLM is available as an optional reference arm, `mlm15`. It was not smoke-tested.

## Frozen settings

- **Model:** `xlm-roberta-base`, revision `e73636d4`.
- **Pretraining:** seed 42, batch 32, AdamW, encoder lr 1e-5, head lr 3.63e-4, 4 epochs = 7,596 steps, max length 128.
- **Fine-tuning:** English only, lr 3e-5, 3 epochs, batch 32, seeds 42 to 46, final model.
- **Hashes:** corpus, model, code and library versions are in [`frozen/manifest.json`](frozen/manifest.json).

| Split | Rows | Use |
|---|---|---|
| `pretrain.jsonl` | 60,771 | Both arms |
| `finetune_en.jsonl` | 3,220 | Fine-tuning |
| `selection.jsonl` | 2,475, 9 languages | Every decision. Whole articles taken out of TyDiQA *train* |
| TyDiQA dev | 5,077 | **Locked test.** Refused until all 10 selection results exist |

No exact or near-duplicate question, and no exact passage sentence, is shared between training and either evaluation set ([`frozen/corpus_report.json`](frozen/corpus_report.json)).

**Primary metric:** mean F1 over the 9 languages on `selection.jsonl`, median over fine-tuning seeds.

## Smoke test

[`frozen/smoke_report.json`](frozen/smoke_report.json), NVIDIA L4.

| Check | `mlm` | `mcm` |
|---|---|---|
| Weights vs the unmodified `pretrain_x.py`, 100 steps | Identical | Identical |
| Weights after stopping at step 50 and resuming | Identical | Identical |
| Time per step | 0.21 s | 0.33 s |
| GPU memory, pretraining | 6.8 GB | 8.7 GB |
| Checkpoint size | 3.1 GB | 4.2 GB |

The scores and losses from 100 steps say nothing about which arm is better.

## Cost of the full pair

| | Estimate | Basis |
|---|---|---|
| Pretraining | 27 min `mlm` + 42 min `mcm` | Measured speed x 7,596 steps |
| Fine-tuning and scoring, 10 runs | 30 to 50 min | Rough, extrapolated from an 11-step run |
| **Total** | **About 2 hours** | |
| Locked test | Another 40 to 60 min | Rough. It repeats the fine-tuning |
| Peak GPU memory | 10 GB of 23 | Measured (fine-tuning) |
| Peak disk | About 11 GB | Two encoders at 1.1 GB, plus old and new checkpoint during a save |

## Commands

```bash
cd ~/research/repos/jepa-humor
bash exp001/launch.sh verify        # check everything against the frozen manifest
bash exp001/launch.sh smoke         # about 7 minutes
bash exp001/launch.sh start pair    # full experiment on the selection set, detached
bash exp001/launch.sh status
bash exp001/launch.sh stop          # saves a checkpoint; run "start pair" again to resume
bash exp001/launch.sh compare
bash exp001/launch.sh test          # locked test, once, at the very end
```

Results go to `~/research/runs/exp001/<arm>/`: `metrics.jsonl`, `pretrain.log`, `encoder/`, `ft/*.json`. Checkpoints are written every 1,000 steps. Fine-tuning runs are short and restart from the beginning if interrupted.

## Unresolved issues

**These limit what the result can show**

1. **The pretraining rows are a reconstruction.** The source is public TyDiQA train, but the original row file and its builder are missing. My rebuild has 68,627 rows against about 68,330, and the rules were fitted to that count and the mask rates. This run is a new experiment, not a reproduction.
2. **One pretraining seed.** Fine-tuning seeds do not measure pretraining variance. A claim in the paper needs at least 3 pretraining seeds per arm.
3. **MCM's settings were tuned on the locked test.** EMA .998 was chosen on TyDiQA dev, while MLM had no such tuning. The test therefore favours MCM and is not a fresh confirmation, even though this experiment does not select on it.
4. **Two things change within the objective.** MCM differs from MLM in both the loss and which network sees the mask. This pair cannot say which one matters.

**Smaller**

5. Fine-tuning ends before its warmup does: 315 steps against a 500-step warmup (360 in the original recipe). The learning rate peaks near 1.9e-5, not 3e-5. Kept as documented.
6. Translated duplicates between pretraining and `selection.jsonl` were not checked. Against TyDiQA dev they were filtered, but the filter finds only about 84% of known translations.
7. `gpu_gate` was never released. A stand-in that does nothing is used, only when the smoke test runs the original script.
8. Original library versions and per-seed scores are missing, so the documented numbers cannot be checked.
9. The selection set was removed from the pretraining rows, so scores will not line up with the documented ones.
