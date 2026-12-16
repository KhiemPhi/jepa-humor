# Evaluation protocol

Written 2026-12-16, after the Experiment 001 pilot was read. It extends `exp001/REPLICATION_PLAN.md`, whose success rule was written before any pilot result and is unchanged.

## How the locked test was already used

- TyDiQA's EMA value (.998) was picked by sweeping both MCM arms from .9999 to .99 and scoring them on **TyDiQA dev** (`REPORT_glue_beir_rankify.md`, section 16.2).
- In that history, MCM's EMA and kNN weight were tuned per task. MLM kept its defaults. The report itself says this favours MCM.
- The sweep compared against a random-mask arm trained on a different row file. On identical rows, the content-word mask's advantage over a random mask was only **+0.50**, below the project's own +0.9 bar.
- **Consequence:** TyDiQA dev cannot confirm MCM. No run in Experiments 001 or 002 has scored it.
- **What remains:** Experiments 001 and 002 inherit EMA .998. Their selection set is separate from TyDiQA dev but has the same question style, so some of that tuning may carry over.

## Role of each set

| Set | Role | Rule |
|---|---|---|
| `selection.jsonl`, 2,475 questions | Development | Already read for four arms. Every later choice uses this set only |
| `confirm.jsonl`, about 2,420 questions, **not built yet** | Primary result | Whole articles, removed from new pretraining and fine-tuning data. Scored once, after everything is fixed |
| TyDiQA dev, 5,077 questions | Secondary | Stays locked. Always reported as "used in earlier tuning" |

The encoders trained so far saw the articles that `confirm.jsonl` would use, so they can never be scored on it. Only newly trained models can.

## Rules

1. The unit of evidence for an objective is the **pretraining seed**. Fine-tuning seeds and question bootstraps do not replace it.
2. Any setting changed for one arm gets the same number of tuning runs in the other arms, on `selection.jsonl`.
3. Every comparison includes plain XLM-R and standard 15% MLM as well as the matched-mask MLM.
4. A changed objective or hyperparameter is a new registered variant, never an edit to an existing arm.
5. Results are reported whichever way they go, with per-language gaps.
