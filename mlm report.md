# MLM gains from a masking strategy

Each task compares two MLM pretrains of `xlm-roberta-base` on the **same rows, same steps, same recipe**. The only difference is which tokens MLM masks:

- **MLM random:** standard random masking.
- **MLM mask:** the task's masking strategy.

Shared recipe: lr 1e-5, batch 32, max_len 128, pretrain seed 42, BERT 80/10/10 corruption.

Scores are **medians over fine-tune seeds 42–46**, and every fine-tune uses the same protocol for both arms.

## Summary

| Task (metric) | Pretrain rows | Mask (MLM masks these tokens) | MLM random | MLM mask | Δ |
|---|---|---|---|---|---|
| TyDiQA-GoldP (F1) | TyDiQA question + context sentence (`tydiqa_qovC`), 4 ep, 8,540 steps | Random **content words** in the context (crand) | 52.49 | **53.42** | **+0.93** |
| XNLI (acc, 15-lang avg) | English–X translate-train pairs (`task_pairs/xnli`), 2 ep, 11,250 steps | 15% of the **X-side** tokens; the English translation stays visible (XE) | 74.41 | **75.12** | **+0.71** |
| MLQA G-XLT, zh→vi + en→de (F1, all 49 question×context language pairs) | zh–vi (Sino-Vietnamese) + en–de sentence pairs (`pairs_vi_de`), 3 ep, 27,300 steps | **Cognates** on the target side (vi / de), whose counterpart is visible in the source (cogx) | 51.41 | **52.64** | **+1.23** |

For reference, base XLM-R (no extra pretraining) scores 50.56 on TyDiQA.

## Per-seed scores

| Task | Arm | s42 | s43 | s44 | s45 | s46 | Median |
|---|---|---|---|---|---|---|---|
| TyDiQA | MLM random (`xt_mlm_tyR15`) | 53.06 | 57.12 | 52.49 | 51.95 | 52.40 | 52.49 |
| TyDiQA | MLM crand (`xt_mlm_tyC4`) | 54.12 | 54.19 | 53.42 | 52.40 | 53.12 | 53.42 |
| XNLI | MLM random (`xt_mlm_xn15`) | 74.41 | 74.78 | 74.31 | 74.08 | 74.51 | 74.41 |
| XNLI | MLM XE (`xt_mlm_xnXE`, s45–46 from `xt_mlm_xnXEr`) | 75.12 | 75.18 | 74.61 | 74.40 | 75.12 | 75.12 |
| MLQA zh→vi + en→de | MLM random (`mk_mlm_randx_vi_de`) | 50.37 | 52.96 | 51.41 | 50.33 | 51.47 | 51.41 |
| MLQA zh→vi + en→de | MLM cognate (`mk_mlm_cogx_vi_de`) | 51.97 | 52.86 | 53.70 | 51.58 | 52.64 | 52.64 |

Notes:

- **TyDiQA:** the mask arm wins on 4 of 5 seeds, and its spread is much tighter. The random arm's 57.12 at s43 is an outlier, so the median is the right summary here.
- **XNLI:** the mask arm's encoder for s42–44 was deleted. s45–46 come from a re-pretrain with the identical command and seed 42 (`xt_mlm_xnXEr`).
- **MLQA:** the mask arm wins on 4 of 5 seeds. Both arms mask a matched fraction of tokens (4.9% cognate vs 4.7% random), so the gain is not from masking more.
- **Density on TyDiQA:** the crand arm masks fewer tokens than standard 15% MLM (7.3% vs 14.0%), so the gain is not from masking more there either.

## Where MLM does not gain (same comparison)

| Task | Mask | MLM random | MLM mask | Δ |
|---|---|---|---|---|
| PAN-X | Entity-keep K | 60.06 | 60.07 | +0.01 |
| PAWS-X | Shared-word O | 85.18 | 84.86 | −0.32 |
| XQuAD | Cognate, one-way | 74.43 | 74.09 | −0.34 |
| MLQA (standard) | Cognate, one-way | 66.79 | 66.39 | −0.40 |

## Sources

- **TyDiQA and XNLI:** `experiment/jcls_tasks/xtreme/results/<arm>/<task>_s42..46.json` (field `avg`). Pretrain args are in each arm's pretrain.json``.
- **MLQA:** `experiment/master_xlm/sinoxenic/results/mk_mlm_{randx,cogx}_vi_de/mlqa_s42..46.json`. The score is the mean F1 over the 49 `gxlt` language pairs. Fine-tuning is English SQuAD, 2 ep, lr 3e-5.
