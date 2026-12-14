# Why does MCM with a mask work? Experiment plan

Written 2026-12-14 (EST). Everything for this plan lives in `experiment/jcls_tasks/xtreme/why/`. Nothing has been launched yet.

## The claim being tested

MCM's student reads the clean row. Its EMA teacher (the student's own lagged copy) reads the row with the mask's words hidden. The student must predict the teacher's summary (CLS vector).

The claim is a causal chain. Each test checks one link:

| Link | Claim | Tests |
|---|---|---|
| 1 | The prediction term is what trains the encoder (not the side terms: variance, covariance, kNN) | A |
| 2 | The mask changes what the encoder represents about the masked words | B, C |
| 3 | Fine-tuned QA uses exactly those words; that's where the gain lands | D, E |
| 2→3 | The mask causes the gain (F), and more mask gives more gain (G) | F, G |
| 4 | EMA .998 works because that's where the teacher's summary carries the most mask-specific signal | H |

**Three ways link 2 could go.** Each is a pre-registered reading in B/C:

- **RECOVER.** The summary stops depending on a masked word because the encoder fills it in from its visible partner: the cognate on the other side, or the question's copy of the word.
- **IGNORE.** The summary drops those words.
- **SALIENCE.** The summary leans on those words *more*.

The student is trained to match its clean-row summary to its own masked-row summary. That rewards becoming *insensitive* to the masked words, so RECOVER or IGNORE is more likely than SALIENCE. Only RECOVER is the "learned the cross-lingual link" story.

## Pairs under test

All are MCM (CLS target), pretrain seed 42, FT seeds 42–46, medians.

| Key | Mask arm | Random arm (same rows) | Current gap |
|---|---|---|---|
| `ty` | `xt_qa_tyC4m8_te` (content-word "crand" mask, `tydiqa_qovC`, EMA .998, 4 ep) | `xt_qarx_tyC4m8_te` (randx, same file; encoder copy at `/tmp/tudao/jcls_tasks/ck_why/ty_rand`) | **55.05 vs 54.55 = +0.50**: below the §16 bar (+0.9) as of 16:27 Dec 14 |
| `mq` | `xt_qa_cpo998_te` (cognate mask, `mlqa_pairs_dense_1way`, EMA .998, 2 ep) | `xt_qarx_cpo998_te` | MLQA 67.74 vs 66.72 = **+1.02** (XTREME protocol) |

**The MLQA pair now carries the story.** The TyDiQA pair's gain shrank to +0.50 once the random arm used the same rows, so TyDiQA tests D–H may be explaining noise. F, G and H are written for TyDiQA because it's the fastest task. For each, the same driver can be pointed at MLQA:
- H: known MLQA gaps exist at EMA .9975 / .998 / .9985 / .999 / .997 (+0.55 / +1.02 / +0.54 / +0.72 / −0.13).
- F and G: squad FT; about 2× the time.

**Decision for the user:** run F/G/H on TyDiQA as written, or on MLQA.

## Files

| File | What it is |
|---|---|
| `common.sh` | Shared paths and env. `args` / `pretrain` rebuild a saved recipe with only the named keys changed. `rmck` deletes only our own checkpoints under `ck_why/` and logs each to `logs/ck_cleanup.log`. |
| `why_common.py` | Pair config; copies of `overlap_tokens` / `random_matched_spans` (the randx mask) from `pretrain_x.py`; bootstrap CI; F1. |
| `build_heldout.py` | Held-out rows for B/C (already built, see below). |
| `bc_probe.py`, `bc_probe.sh` | Tests B and C |
| `a_gradshare.sh`, `a_parse.py` | Test A |
| `why_ty_ablate.py`, `de_ty.sh`, `de_ty_where.py` | Tests D and E, TyDiQA |
| `mq_coglex.py`, `why_mq_ablate.py`, `de_mq.sh`, `de_mq_where.py` | Tests D and E, MLQA |
| `f_nomask.sh` | Test F |
| `g_dose.sh` | Test G |
| `h_emasignal.sh`, `h_parse.py` | Test H |
| `fgh_summary.py` | Collects every result into `res/SUMMARY.json` and prints one verdict per test |

**Code changes** to the experiment copy `master_xlm/sinoxenic/pretrain_x.py`. Both flags are gated and default-off; backup at `/tmp/claude-1624617915/-home-tudao-jepa-humor/37770f39-7537-4a30-8cd3-ad811713d958/scratchpad/pretrain_x.py.bak_why`.
- `--mix_randx p` (test G): with `--mask cogx`, a fixed share p of rows gets the randx twin spans. The rng is the same as the random arm's, so those rows get exactly the random arm's mask.
- `--log_tsig N` (test H): read-only. Every N steps it prints teacher-signal stats on a fixed 64-row probe batch.

Both compile. Neither has been smoke-tested on GPU yet (that run was stopped). **Step 0 below does it.**

**Held-out rows** (`data/`, built):
- `ty_dev_rows.jsonl`: 3,482 TyDiQA-GoldP **dev** rows. Each row is the question plus the passage sentence holding the answer. The crand mask is rebuilt the same way as `qovC`. Each row also stores the question-overlap words and their position in the question.
- `mq_xnli_rows.jsonl`: 4,000 **XNLI** cognate rows (zh–vi / en–de). Same cognate recipe, different corpus, never in the MLQA rows. Each cognate is stored with its partner.

## The tests

Costs assume our GPUs are shared with `minimal_hvs`, which makes everything about 2–3× slower than on an idle GPU.

### Step 0: smoke test of the new flags (~5 min, 1 GPU)
Run the TyDiQA mask recipe with `max_rows=960 epochs=1 mix_randx=0.5 log_tsig=5 grad_share=10` to a scratch `ck_why/` dir, then delete it. Pass if:
- `tsig` and `gradnorm` lines print;
- `masked/tok` sits between the two arms' values (.061 and .073).

### A: does the prediction term train the encoder? (link 1)
- **Runs:** the 4 recipes (TyDiQA and MLQA × mask and random) on a 6,400-row random sample, 1 epoch = 200 steps, with the existing `--grad_share 10`. Full-length trajectories for the TyDiQA mask recipe come from H (`--grad_share 500`).
- **Command:** `bash a_gradshare.sh <gpu>` (~30–40 min) → `res/a_gradshare.json`
- **Measure:** `share_inv` = gradient norm of the prediction term / sum of all four terms' norms, on the student encoder.
- **Pre-registered:** the story holds for an arm if its median share ≥ 0.10. Below that, the side terms drive learning, and the story becomes "the regularisers do the work; the mask only shapes their input".
- **Caveat:** 200 steps covers early training only, and the LR schedule is compressed. H gives the full run.

### B and C: what does the mask change inside the encoder? (link 2)
- **Runs:** inference only. Encoders: XLM-R base, MCM random, MCM mask. Input is the pretraining format `<s> zh </s></s> x </s>`; last layer.
- **Command:** `bash bc_probe.sh <gpu>` (~20 min) → `res/bc_ty.json`, `res/bc_mq.json`
- **B, sensitivity:** `sens = 1 − cos(CLS clean, CLS masked)`, for:
  - the target mask;
  - its randx twin;
  - target plus the partner also masked (`both`).
  - `recovery = sens(both) − sens(target)` measures how much the summary uses the visible partner to cover the hole.
- **C1, content probe:** a ridge map from the clean CLS to the base-XLM-R embedding of the hidden words, fitted on even rows. Score = top-1 retrieval on odd rows (chance about 1/1,700).
- **C2, link:** the masked span's hidden state; does its nearest visible token land in its partner (chance printed)? This is the MCM version of the MLM `ty_qov_tsne2` link test, where MLM question-overlap scored 62.7% vs base 38.3%.
- **Pre-registered readings** (differences = mask − random, 95% bootstrap CI over rows):

  | Reading | Condition |
  |---|---|
  | RECOVER | sens(target) lower, recovery higher, link higher |
  | IGNORE | sens(target) lower, recovery not higher, probe lower |
  | SALIENCE | sens(target) higher, probe higher |
  | NONE | every CI contains 0. The mask doesn't change the representation, and the story falls back to data exposure (as found for XNLI). |

- **Caveat:** the EMA teacher and predictor were not saved, so B uses the student as a stand-in for the teacher. At EMA .998 and the end of training they are close, but not identical.

### D and E: where does the gain land, and does it depend on the masked words? (link 3)

**TyDiQA.** `bash de_ty.sh <gpu_mask> <gpu_rand>` (~1.5 h)
- 5 FTs per arm with `--save_model`. Each FT model is scored under deletion, then deleted.
- The intact score re-checks the medians (same seeds → same numbers).
- **D, where:** gap by answer type (non-numeric / numbers with 0–2, 3–9, 10+ others: the bins where the MLM question-overlap mask gained +7) and by language.
  - **Pre-registered:** CONCENTRATED if one bin's CI > 0 and its gap ≥ 2× the overall gap; otherwise SPREAD.
- **E, why:** delete the passage copies of question words (`anchors_del`), non-question content words (`content_del`: the kind of word crand hid), or the same number of random non-question words (`control_del`).
  - **Pre-registered:** reliance on a word type if deleting it leaves < 0.5× the intact gap, while `control_del` keeps ≥ 0.7×. That's the same rule that passed for MLM: 3.82 → 1.11 vs 2.79.

**MLQA.** `bash de_mq.sh <gpu_mask> <gpu_rand>` (~3 h)
- 5 G-XLT FTs (`ft_mlqa.py`) per arm with `--save_model`, scored under deletion, then deleted.
- **D, where:** gap on same-language cells, cross-language cells, the 8 cognate-pair cells, and cells with ar/hi (languages in no pretraining row).
  - **Pre-registered:** CROSS-LINGUAL if the cross-language CI > 0 and the cross gap > same-language gap + 0.5 (the MLM cognate pair showed +1.46 vs −0.09). UNSEEN-TRANSFER if the ar/hi CI > 0.
- **E, why:** on the 8 cognate cells, delete the context cognates of question words vs the same number of length-matched random spans. Cognates are found by the exact matchers that built the pretraining rows (`mq_coglex.py`).
  - Only 1–42% of questions per cell contain a deletable cognate (CPU check: es–de 1%, en–es 42%). E is scored on those questions only.
  - **Pre-registered:** COGNATE reliance under the same 0.5× / 0.7× rule.
- **Caveat:** per-question F1 approximates the official MLQA scorer (zh per character, others per whitespace token). Cell-level D uses the official scorer from `ft_mlqa.py`.

### F: does the mask cause the gain? (no-mask teacher)
- **Runs:** the TyDiQA mask recipe with only `--cog_keep 0.0` (an existing flag): no span is masked, so the teacher sees the clean row. Rows, steps, EMA and seed are unchanged. Then 5 FTs.
- **Command:** `bash f_nomask.sh <gpu>` (~2–2.5 h)
- **Pre-registered:**
  - MASK CAUSES THE GAIN if mask − no-mask ≥ 0.9;
  - MASK NOT NEEDED if no-mask ≥ mask − 0.3.

### G: more mask, more gain? (dose-response)
- **Runs:** the TyDiQA mask recipe with `--mix_randx` 0.67 and 0.33 (33% and 67% of rows keep content-word spans). The endpoints are the existing mask arm (100%) and random arm (0%). 2 pretrains + 10 FTs.
- **Command:** `bash g_dose.sh <gpu_a> <gpu_b>` (~3 h)
- **Pre-registered:** DOSE-RESPONSE if Spearman(content share, median) ≥ 0.8 over the 4 points.
- **Caveat:** randx masks fewer tokens than crand (.061 vs .073), so the dose also changes how much is masked.

### H: why only EMA .998? (teacher signal)
- **Runs:** the TyDiQA mask recipe at EMA .995 / .998 / .999 / .9999, with `--log_tsig 100 --grad_share 500`. No FT; each checkpoint is deleted.
- **Command:** `bash h_emasignal.sh <gpu> [<gpu> ...]` (4 pretrains, ~2–2.5 h on 2 GPUs)
- **Measures**, on a fixed probe batch:
  - `sig_mask` and `sig_rand`: how much the target mask, and its random twin, shift the teacher's summary away from the clean summary;
  - `drift`: how far the teacher's masked summary moves per 100 steps;
  - `R_spec = (sig_mask − sig_rand) / drift`.
- **Pre-registered:** the teacher-signal story holds if R_spec peaks at .998 AND Spearman(R_spec, known gap) ≥ 0.8. Known gaps: .9999 −1.43 / .999 +0.53 / .998 +1.34 / .995 −1.62.
- **Caveats:**
  - The known gaps used the older random twin on `qovS` rows; at .998 the same-rows gap is now +0.50.
  - The .998 run should repeat the original losses exactly (45.24 / 96.42 / 87.94 / 65.55). If it doesn't, `--log_tsig` changed training and H is void.

## Order and decision points

1. **Step 0** (5 min).
2. **A + B/C** (~1 h, in parallel). If A fails, or B/C reads NONE on both pairs, stop and rethink before spending GPU-hours on D–H.
3. **D/E** for MLQA, plus TyDiQA if wanted; **H** in parallel.
4. **F, G** last: they're the most expensive and only matter once D/E show where the gain is.
5. `python fgh_summary.py` → `res/SUMMARY.json`. Each finished test gets a line in `../SUMMARY.md`.

**Total:** about 10–12 h wall-clock on GPUs 1 and 4 with MLQA D/E; about 7–8 h for TyDiQA only.

## Rules followed
- Pretrain seed 42 only; FT seeds 42–46; medians.
- Predictions above are written before any number. The B/C smoke run printed numbers on 120 rows; they were not read and the files were deleted.
- New code is gated and default-off, in the experiment copy only (never main src).
- Only our own checkpoints are deleted, all under `/tmp/tudao/jcls_tasks/ck_why/`, each logged in `logs/ck_cleanup.log`. `ck_xtreme/*` encoders are only read.
- GPUs 1/2/4/0 only (`gpu_gate` waits for 10 GB). Never GPUs 3/5/6/7.
