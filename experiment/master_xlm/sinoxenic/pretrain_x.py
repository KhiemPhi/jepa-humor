"""Continued pretraining of xlm-roberta-base on zh<->vi parallel pairs ("<zh></s></s><vi>") with a chosen
objective and masking strategy. Models come from the frozen src copy next to this file (PYTHONPATH).

--obj   jtok : canonical token JEPA  - context encoder sees the MASKED pair, EMA target sees the clean pair,
               predictor output scored at the masked positions (jepa_loss: inv + std + cov + kNN)
        jcls : the repo's default JEPA (AdvGLUE runs) - context sees the clean pair, EMA target sees the
               masked pair, loss on CLS only
        mlm  : TLM-style MLM - BERT 80/10/10 at the masked positions, pretrained XLM-R lm_head
--mask  rand15 : 15% random tokens over the whole pair (standard TLM)
        randx  : random vi spans, matched to the cognate spans in number and length (syllables), never
                 overlapping a cognate  -> control for "how much / which side" is masked
        cogx   : the vi side of every train-lexicon cognate (zh visible)  -> near-deterministic target
        cogzh  : the zh side of every train-lexicon cognate (vi visible)  -> ambiguous target
Masks are static per example (rng seeded by (seed, index)), like the repo's dynamic_masking: false.
"""
import argparse, json, math, os, random, time
import numpy as np
import torch
from torch import amp
from transformers import AutoTokenizer, AutoModel
from jepa_humor.jepa import JEPA, MLMJEPA
from jepa_humor.train_ssl import build_optimizer_and_scheduler

p = argparse.ArgumentParser()
p.add_argument("--obj", required=True, choices=["jtok", "jcls", "mlm", "ctr"])   # 2026-12-14 gated: + "ctr" = contrastive translation-ranking baseline (needs --xview 1 --xview_mask 0); others unchanged
p.add_argument("--mask", required=True, choices=["rand15", "randx", "cogx", "cogzh", "cograndx", "cogeither", "cogboth", "randboth", "randzh", "xside15"])   # 2026-12-10 gated: xside15 = XNLI XE recipe on single-sentence rows (new choice; others unchanged)   # 2026-11-21 gated: cograndx = cogx UNION randx (new choice; others unchanged)
p.add_argument("--data", required=True)
p.add_argument("--init", default="FacebookAI/xlm-roberta-base")
p.add_argument("--out", required=True)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--epochs", type=int, default=1)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--max_len", type=int, default=128)
p.add_argument("--knn", type=float, default=0.1)
p.add_argument("--max_rows", type=int, default=0)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--target_center", type=float, default=0.0)   # 2026-11-20 gated: running-mean centring of JEPA targets (momentum); 0 = unchanged
p.add_argument("--target_avg_layers", type=int, default=0)   # 2026-11-20 gated: data2vec-style target (top-K layers, instance-normed); 0 = unchanged
p.add_argument("--ctx_layer", type=int, default=-1)   # 2026-12-01 gated (XNLI H57): context CLS from this encoder layer (use with --target_layer L); -1 = unchanged
p.add_argument("--target_layer", type=int, default=-1)   # 2026-11-20 gated: EMA layer used as JEPA target (0 = embeddings); -1 = unchanged
p.add_argument("--predictor", default="transformer", choices=["transformer", "mlp"])   # 2026-11-20 gated: mlp = per-position predictor (cannot attend to other tokens)
p.add_argument("--inv_weight", type=float, default=1.0)   # 2026-11-20 gated: scales the JEPA invariance term (768 = sum over dims); 1.0 = unchanged
p.add_argument("--std_weight", type=float, default=0.1)   # 2026-11-20 gated: variance term weight; 0.1 = unchanged
p.add_argument("--cov_weight", type=float, default=0.04)   # 2026-11-20 gated: covariance term weight; 0.04 = unchanged
p.add_argument("--grad_share", type=int, default=0)   # 2026-12-08 gated (XNLI H221): N > 0 = every N steps print per-term (inv/std/cov/knn) gradient norms on the student encoder + cos(inv, knn); 0 = unchanged
p.add_argument("--log_parts", type=int, default=0)   # 2026-12-02 gated: print weighted loss components at each log step; 0 = unchanged
p.add_argument("--dyn_mask", type=int, default=0)   # 2026-11-21 gated: 1 = redraw the mask every time a row is loaded (unseeded); 0 = static (unchanged)
p.add_argument("--cog_keep", type=float, default=1.0)   # 2026-11-21 gated: each cognate span masked with this prob (cogx/cograndx); 1.0 = unchanged
p.add_argument("--extra_x", type=float, default=0.0)   # 2026-11-21 gated: also mask this fraction of random x-side tokens; 0 = unchanged
p.add_argument("--rand_keep", type=float, default=1.0)   # 2026-12-09 gated (H285): randx keeps each matched random span with this prob (= the twin of --cog_keep); 1.0 = unchanged
p.add_argument("--target_num_masks", type=int, default=1)   # 2026-11-21 gated: JEPA target averaged over K maskings (src jepa.py); 1 = unchanged
p.add_argument("--target_pool", default="cls", choices=["cls", "masked"])   # 2026-11-21 gated: jcls target = mean of EMA states at masked positions; cls = unchanged
p.add_argument("--save_fracs", default="")   # 2026-11-21 gated: e.g. "0.25,0.5,0.75" -> also save encoder at those fractions of total steps (out/encoder_fXX); "" = unchanged
p.add_argument("--pred_warmup", type=int, default=0)   # 2026-11-27 gated (XTREME diag): encoder frozen for the first N steps while the fresh predictor trains (repo enc_delay_steps / pred_warmup_steps); 0 = unchanged
p.add_argument("--xview", type=int, default=0)   # 2026-11-28 gated (XTREME; = jcls_tasks pretrain_t4 --xview, the XNLI x2en recipe): 1 = jcls context = the zh-side sentence ALONE (clean),
                                                  # target = EMA CLS of the x-side sentence ALONE (translation view), so separately-encoded sentences are aligned (what Tatoeba/BUCC test); 0 = unchanged (concatenated pair)
p.add_argument("--xview_mask", type=int, default=1)   # with --xview: 1 = mask the target sentence per --mask (cogx = its aligned/cognate words); 0 = clean target
p.add_argument("--xview_r15", type=int, default=0)   # 2026-12-14 gated (WHY baselines, user: tasks with no section-16 mask use MLM's standard masking): 1 = with --xview --xview_mask 1 --mask rand15, mask a random 15% of the target view's tokens (as MLM15 picks them); 0 = unchanged (rand15 under xview = clean target)
p.add_argument("--xview_randx", type=int, default=0)   # 2026-12-03 gated (UD-POS H98): 1 = with --xview --xview_mask 1 --mask randx, mask word-count-matched random English words (random_matched_spans) in the target; 0 = unchanged (randx under xview = clean target)
p.add_argument("--xview_swap", type=float, default=0.0)   # 2026-11-28 gated: with --xview --xview_mask 0, prob. of reversing the pair direction (context = x sentence, target = zh sentence); 0 = unchanged
p.add_argument("--target_eval", type=int, default=0)   # 2026-11-28 gated (ported from jcls_tasks/pretrain_t4.py): 1 = EMA target encoder in eval mode (no dropout in the target); 0 = unchanged
p.add_argument("--enc_dropout", type=float, default=-1)   # 2026-11-28 gated (ported): >=0 = context-encoder dropout during PRETRAINING only (saved config keeps XLM-R 0.1); -1 = unchanged
p.add_argument("--xm_wwm", type=int, default=0)   # 2026-12-09 gated (XNLI H268): 1 = with --mlm_side xm, mask whole X words (all sentencepiece pieces; words > 4 pieces split per piece) to ~xm_rate of X tokens; 0 = unchanged
p.add_argument("--jtok_tgt_xonly", type=int, default=0)   # 2026-12-09 gated (XNLI H264): 1 = with --mlm_side xm, the jtok EMA teacher sees only the X pair (EN tokens attention-masked); 0 = unchanged
p.add_argument("--target_inorm", type=int, default=0)   # 2026-12-08 gated (XNLI H260): 1 = data2vec instance-norm target (needs --target_avg_layers > 0); 0 = unchanged
p.add_argument("--jtok_corrupt", type=int, default=0)   # 2026-12-08 gated (XNLI H255): 1 = jtok student input uses BERT 80/10/10 at masked positions (as MLM); 0 = unchanged (100% <mask>)
p.add_argument("--lr_pred_mult", type=float, default=1.0)   # 2026-12-08 gated (XNLI H253): scales the auto predictor lr; 1.0 = unchanged
p.add_argument("--pred_layers", type=int, default=0)   # 2026-12-08 gated (XNLI H251): >0 = transformer-predictor depth; 0 = unchanged (2)
p.add_argument("--pred_dropout", type=float, default=-1)   # 2026-11-28 gated (ported): >=0 = predictor dropout; -1 = unchanged (0.1)
p.add_argument("--save_target", type=int, default=0)   # 2026-11-28 gated: 1 = also save the EMA target encoder to out/target_encoder (DINO/I-JEPA-style release); 0 = unchanged
p.add_argument("--pair_rows", type=int, default=0)   # 2026-11-29 gated (H41, XNLI/PAWS-X task data): 1 = rows hold sentence pairs zh/zh2 (X) and x/x2 (English); with --xview the
                                                      # context is the X pair and the target the English pair; with --obj mlm --mask rand15 the input is both pairs concatenated; 0 = unchanged
p.add_argument("--pair_mask", type=int, default=0)   # 2026-12-03 gated (PAWS-X H114): with --pair_rows 1, 1 = mask the English-pair words given by r["x_spans"]/r["x2_spans"] (xview: target mask; mlm: same tokens in the concat input); 0 = unchanged
p.add_argument("--pair_cs", type=float, default=0.0)   # 2026-12-05 gated (XNLI H152): with --pair_rows 1 --xview 1, prob. that the context pair is CODE-SWITCHED
p.add_argument("--pair_wcs", type=float, default=0.0)   # 2026-12-05 gated (XNLI H167): with --pair_rows 1 --xview 1, prob. per aligned X unit (rows need "wa"/"wa2" from build_task_xnli_wa.py) of replacing it by its aligned English word in the CONTEXT (word-level code-switching; target unchanged); 0 = unchanged
                                                       # (X premise + English hypothesis, or English premise + X hypothesis, coin flip); target unchanged (English pair); 0 = unchanged
p.add_argument("--group_batches", type=int, default=0)   # 2026-12-04 gated (PAWS-X H118): 1 = batches packed from groups of same-language pair rows sharing an English sentence (kNN neighbours then differ by swap content); 0 = unchanged (random shuffle)
p.add_argument("--layer_upd_mult", default="")   # 2026-12-09 gated (XNLI H271): "l:m,l:m" = exact update multiplier for student encoder layer l after each AdamW step (like --emb_lr_mult); "" = unchanged
p.add_argument("--emb_lr_mult", type=float, default=1.0)   # 2026-12-01 gated (TyDiQA H70): embedding block (word/pos/type emb + LN) update scaled by this factor after each AdamW step (= lr x mult for those params); 1.0 = unchanged
p.add_argument("--ema_const", type=float, default=0.0)   # >0: constant EMA decay (repo ema_schedule=constant); 0 = cosine ramp (unchanged)
p.add_argument("--knn_ridge", type=float, default=1e-4)   # 2026-12-04 gated (PAN-X H126): kNN-term covariance ridge passed to jepa_loss (as pretrain_t4); 1e-4 = unchanged
p.add_argument("--knn_tau", type=float, default=1.0)   # 2026-12-04 gated (PAN-X H126): kNN-term softmax temperature passed to jepa_loss; 1.0 = unchanged
p.add_argument("--xview_xmask", default="")   # 2026-12-06 gated (XNLI H188): with --pair_rows 1 --xview_swap 1 (EN->X), mask the X TARGET pair: "hn" = whole X premise + X hypothesis
                                               # tokens also in the X premise (target keeps what the X hypothesis adds), "rand" = same count of random X tokens; "" = unchanged
p.add_argument("--pair_ph", default="")   # 2026-12-07 gated (XNLI H194, user idea): with --obj jcls --pair_rows 1 --xview 1: "p2h" = context premise alone -> target EMA CLS of the hypothesis alone, "h2p" = reverse; "" = unchanged
p.add_argument("--ph_lang", default="all")   # H194: "en" = English pair, "x" = X pair, "all" = per row EN or X (p .5, fixed per row, seed), "xe" = X context -> EN target, "ex" = EN context -> X target
p.add_argument("--xm_mask", default="")   # 2026-12-07 gated (XNLI H197): with --mlm_side xm, "nc" = pick the masked X-pair tokens only among those whose subword id is NOT in the EN pair (same count as random); "" = unchanged
p.add_argument("--fresh_mask", type=int, default=0)   # 2026-12-07 gated (XNLI H198): 1 = pair-row MLM/jtok masks re-drawn each epoch with rng [seed, i, epoch] (epoch 0 = unchanged); 0 = same mask every epoch
p.add_argument("--xm_rate", type=float, default=0.15)   # 2026-12-07 gated (XNLI H196): with --mlm_side xm, fraction of X-pair tokens masked (EN pair visible); 0.15 = unchanged
p.add_argument("--mlm_side", default="")   # 2026-12-06 gated (XNLI H191): with --obj mlm --pair_rows 1, "en" = MLM on the English pair only, "x" = X pair only, "xm" = concat X+EN with only X-pair tokens masked (H193); "ex" = concat with only EN-pair tokens masked at --xm_rate (H210, 2026-12-07); "both" = same concat + random 15% on both pairs as "" (= MLM15 masks), only sets the predictor length to 256 for --obj jtok (H211); "" = unchanged (concat)
p.add_argument("--xview_cons", type=int, default=0)   # 2026-12-06 gated (XNLI H181): with --pair_rows 1 --xview_swap 1, target = mean raw EMA CLS of K translations (own X + row["xk"], build_task_xnli_cons.py); 0 = unchanged
p.add_argument("--jtok_dir", default="")   # 2026-12-07 gated (XNLI H216, user): with --obj jtok, "cm" = student sees CLEAN input, EMA teacher sees MASKED input, loss on all non-pad tokens (= train_ssl.py standard JEPA); "cmm" = same direction, loss on masked positions only; "cmu" = same direction, loss on UNMASKED non-pad positions only (H218); "" = unchanged (student masked, teacher clean)
p.add_argument("--save_head", type=int, default=0)   # 2026-12-10 gated DIAG (MLM report, XNLI masked-word test): 1 = with --obj mlm also save the trained MLM head (transform + bias; decoder is tied to the saved word embeddings) to out/mlm_head.pt; 0 = unchanged
p.add_argument("--knn_lowmem", type=int, default=0)   # 2026-12-07 gated (XNLI H210): 1 = memory-light exact pairwise Mahalanobis in the kNN term (needed when ~1.7k tokens are masked per batch); 0 = unchanged
p.add_argument("--mix_randx", type=float, default=0.0)   # 2026-12-14 gated (WHY test G, dose-response): with --mask cogx (no xview/pair_rows), each row (fixed per row, rng [seed, i, 301]) uses the randx spans instead of its stored x_spans with this prob.; 0 = unchanged
p.add_argument("--randx_langs", default="")   # 2026-12-15 gated (WHY-7, MLQA per-pair split): with --mask cogx, rows whose r["lang"] is in this comma list use the randx twin spans (same rng as --mask randx); "" = unchanged
p.add_argument("--randx_mult", type=int, default=1)   # 2026-12-16 gated (WHY-12, TyDiQA rate): random_matched_spans draws this many spans per cognate span (2 = ~2x masked rate; same no-overlap rules); 1 = unchanged
p.add_argument("--ctr_tau", type=float, default=0.05)   # 2026-12-14 (--obj ctr only): InfoNCE temperature
p.add_argument("--ctr_mlm", type=float, default=0.0)   # 2026-12-14 (--obj ctr only): > 0 = add this x MLM (15%, BERT 80/10/10, dynamic) on the concat X </s></s> EN row (InfoXLM-style); 0 = contrastive only
p.add_argument("--keep_copy", default="")   # 2026-12-16 gated (WHY-V4, user): strong content mask on the X side (XNLI: --mlm_side xm X pair; TyDiQA: plain pair rows, passage). "mask" = hide EVERY X token except copyable ones (subword id also in the other segment: EN pair / question) and tokens with a digit; "rand" = twin, the same number of X tokens at random; "flip" = hide ONLY the copyable+digit X tokens (keep the rest); "fliprand" = its twin, same count at random; "flipnd"/"flipndrand" = flip without the digit rule (digits stay visible) + twin; "sdiff"/"sdiffrand" (XNLI only) = hide X-premise tokens whose id is in the X hypothesis (keep the differing words) + twin; "" = unchanged
p.add_argument("--xview_tgt", default="")   # 2026-12-16 gated (WHY-R retrieval): with --xview 1 --xview_mask 0, "self" = target view is the context X sentence itself (not its translation), "shuf" = target = English of a random other row (fixed permutation, seed); "" = unchanged
p.add_argument("--xview_tgt_p", type=float, default=1.0)   # 2026-12-16 gated (WHY-R dose): with --xview_tgt, prob. per row (fixed, rng [seed, i, 778]) that the row uses it; other rows keep the translation target; 1.0 = unchanged
p.add_argument("--log_tsig", type=int, default=0)   # 2026-12-14 gated DIAG (WHY test H): N > 0 = every N steps print teacher-signal stats on a fixed 64-row probe batch (no effect on training); 0 = unchanged
a = p.parse_args()
assert a.mix_randx == 0 or (a.mask == "cogx" and not a.xview and not a.pair_rows and a.cog_keep >= 1.0), "--mix_randx needs --mask cogx (no xview/pair_rows/cog_keep)"
assert not a.randx_langs or (a.mask == "cogx" and not a.xview and not a.pair_rows and a.cog_keep >= 1.0 and a.mix_randx == 0), "--randx_langs needs plain --mask cogx"
assert a.log_tsig == 0 or (a.obj == "jcls" and not a.xview and not a.pair_rows), "--log_tsig needs --obj jcls on single-pair rows"
assert a.jtok_dir in ("", "cm", "cmm", "cmu") and (not a.jtok_dir or a.obj == "jtok")
if a.log_parts:
    import jepa_humor.jepa as _jj; _jj.LOG_PARTS = True
if a.grad_share:   # gated (H221)
    assert a.obj != "mlm", "--grad_share is for JEPA objectives"; import jepa_humor.jepa as _jg0; _jg0.GRAD_PARTS = True
if a.knn_lowmem:
    import jepa_humor.jepa as _jm; _jm.KNN_LOWMEM = True
if a.knn_ridge != 1e-4 or a.knn_tau != 1.0:   # gated: wrap the module-level jepa_loss that JEPA.forward calls; defaults leave it untouched
    import jepa_humor.jepa as _jk; _jl0 = _jk.jepa_loss
    _jk.jepa_loss = lambda *x, **kw: _jl0(*x, **{"knn_ridge": a.knn_ridge, "knn_tau": a.knn_tau, **kw})
    print(f"knn_ridge={a.knn_ridge} knn_tau={a.knn_tau}", flush=True)

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
dev = torch.device("cuda")
from gpu_gate import wait_for_gpu; wait_for_gpu()   # 2026-11-19: wait for room instead of OOM
BASE = "FacebookAI/xlm-roberta-base"
tok = AutoTokenizer.from_pretrained(BASE)
rows = [json.loads(l) for l in open(a.data)]
assert not a.xview or a.obj in ("jcls", "ctr"), "--xview is jcls/ctr only"
assert not a.xview_r15 or (a.xview and a.xview_mask and a.mask == "rand15"), "--xview_r15 needs --xview 1 --xview_mask 1 --mask rand15"
assert a.obj != "ctr" or (a.xview and not a.xview_mask and not a.log_tsig and not a.grad_share and (not a.pair_rows or not (a.pair_mask or a.pair_cs or a.pair_wcs or a.xview_swap
    or a.pair_ph or a.xview_cons > 1 or a.xview_xmask))), "--obj ctr needs --xview 1 --xview_mask 0 (clean views; with --pair_rows: X pair vs English pair, no other pair options)"
assert a.xview_swap == 0 or (a.xview and not a.xview_mask), "--xview_swap needs --xview 1 --xview_mask 0"
assert a.pair_cs == 0 or (a.pair_rows and a.xview), "--pair_cs needs --pair_rows 1 --xview 1"
assert a.xview_cons <= 1 or (a.pair_rows and a.xview and a.xview_swap >= 1 and not a.pair_mask and not a.pair_cs and not a.pair_wcs and "xk" in rows[0]), \
    "--xview_cons needs --pair_rows 1 --xview 1 --xview_swap 1 (no pair_mask/cs/wcs) and rows with xk"
assert not a.pair_ph or (a.pair_ph in ("p2h", "h2p") and a.ph_lang in ("en", "x", "all", "xe", "ex") and a.obj == "jcls" and a.pair_rows and a.xview and not a.xview_mask
    and a.xview_swap == 0 and not a.pair_mask and not a.pair_cs and not a.pair_wcs and a.xview_cons <= 1 and not a.xview_xmask), "--pair_ph needs --obj jcls --pair_rows 1 --xview 1 --xview_mask 0 --xview_swap 0 (no other pair options)"
assert not a.xm_mask or (a.xm_mask in ("nc", "hn") and a.mlm_side == "xm"), "--xm_mask nc/hn needs --mlm_side xm"   # 2026-12-09 (XNLI H269): + "hn"
assert not a.fresh_mask or (a.pair_rows and not a.dyn_mask and not a.xview and not a.pair_mask and a.obj in ("mlm", "jtok")), "--fresh_mask needs pair-row mlm/jtok, no dyn_mask/xview/pair_mask"
EPOCH = 0   # gated (H198): read by DS when --fresh_mask 1 (DataLoader workers are re-forked each epoch)
assert a.xm_rate == 0.15 or (a.mlm_side == "xm" and 0 < a.xm_rate <= 1) or (a.mlm_side == "ex" and 0 < a.xm_rate <= 1) or (a.xm_rate == 0 and a.mlm_side == "xm" and a.obj == "jtok" and a.jtok_dir == "cm"), "--xm_rate needs --mlm_side xm/ex (0 = no masked token: 2026-12-14 WHY test F, jtok cm only)"   # 2026-12-08 (XNLI H242): xm also allows 1.0 (whole X pair masked); default unchanged
assert a.mlm_side in ("", "en", "x", "xm", "ex", "both") and (not a.mlm_side or (a.obj in ("mlm", "jtok", "jcls") and a.pair_rows and not a.pair_mask and not a.xview)), "--mlm_side needs --obj mlm/jtok --pair_rows 1 (no pair_mask/xview)"
assert a.xview_xmask in ("", "hn", "rand") and (not a.xview_xmask or (a.pair_rows and a.xview and a.xview_swap >= 1 and not a.pair_mask and not a.pair_cs
    and not a.pair_wcs and a.xview_cons <= 1)), "--xview_xmask hn|rand needs --pair_rows 1 --xview 1 --xview_swap 1 (no pair_mask/cs/wcs/cons)"
assert a.pair_wcs == 0 or (a.pair_rows and a.xview), "--pair_wcs needs --pair_rows 1 --xview 1"
if a.max_rows: rows = rows[:a.max_rows]
assert not a.keep_copy.startswith("sdiff") or a.pair_rows, "--keep_copy sdiff needs XNLI pair rows"
assert a.keep_copy in ("", "mask", "rand", "flip", "fliprand", "flipnd", "flipndrand", "sdiff", "sdiffrand") and (not a.keep_copy or (not a.xview and ((a.pair_rows and a.mlm_side == "xm" and not a.xm_mask and not a.xm_wwm) or (not a.pair_rows and a.mask in ("cogx", "randx") and not a.extra_x and not a.randx_langs and a.mix_randx == 0)))), "--keep_copy needs --mlm_side xm pair rows or plain cogx/randx rows"
assert a.xview_tgt in ("", "self", "shuf") and (not a.xview_tgt or (a.xview and not a.xview_mask and a.xview_swap == 0 and not a.pair_rows)), "--xview_tgt needs --xview 1 --xview_mask 0, no swap/pair_rows"
SHUF = np.random.default_rng([a.seed, 777]).permutation(len(rows)) if a.xview_tgt == "shuf" else None   # gated (WHY-R)
print(f"{len(rows)} pairs from {a.data}; obj={a.obj} mask={a.mask} lr={a.lr} epochs={a.epochs}", flush=True)
SPECIAL = {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}

DIGIT_IDS = {i for t_, i in tok.get_vocab().items() if any(c.isdigit() for c in t_)} if a.keep_copy else set()   # gated (WHY-V4)
def overlap_tokens(offsets, seq_ids, spans, side):
    out = set()
    for t, ((s, e), sid) in enumerate(zip(offsets, seq_ids)):
        if sid != side or e <= s: continue
        for a_, b_ in spans:
            if s < b_ and e > a_: out.add(t); break
    return out

def random_side0_tokens(offsets, seq_ids, r, rng, free=False):
    """2026-11-30 gated (randboth only): side-0 control for cogboth - per zh-side cognate span, a random contiguous window of the
    same token length on side 0, never overlapping a (held) cognate token or an earlier window."""
    side0 = [t for t, ((s, e), sid) in enumerate(zip(offsets, seq_ids)) if sid == 0 and e > s]
    blocked = set() if free else overlap_tokens(offsets, seq_ids, r["zh_spans"] + r.get("held_zh_spans", []), 0); out = set()   # free: randzh only
    for sp in r["zh_spans"]:
        n = len(overlap_tokens(offsets, seq_ids, [sp], 0))
        if n == 0: continue
        starts = [i for i in range(len(side0) - n + 1) if side0[i + n - 1] - side0[i] == n - 1 and not any(side0[i + k] in blocked | out for k in range(n))]
        if not starts: continue
        i = starts[rng.integers(len(starts))]; out.update(side0[i:i + n])
    return out

def random_matched_spans(r, rng):
    """Same number of x-side spans with the same unit lengths as the cognates, random positions, no overlap
    with cognate (or held-out cognate) units; a span stays inside one eojeol/word group."""
    units = r["x_units"]
    blocked = set()
    for s, e in r["x_spans"] + r.get("held_x_spans", []):
        for i, (us, ue, _) in enumerate(units):
            if us < e and ue > s: blocked.add(i)
    lens = []
    for s, e in r["x_spans"]:
        lens.append(sum(1 for us, ue, _ in units if us < e and ue > s))
    if a.randx_mult > 1: lens = lens * a.randx_mult   # gated (WHY-12)
    out = []
    for n in lens:
        starts = [i for i in range(len(units) - n + 1)
                  if all((i + k) not in blocked and units[i + k][2] - units[i][2] == (k if r["lang"] == "vi" else 0)
                         for k in range(n))]
        if not starts: continue
        i = starts[rng.integers(len(starts))]
        blocked.update(range(i, i + n))
        out.append([units[i][0], units[i + n - 1][1]])
    return out

class DS(torch.utils.data.Dataset):
    def __len__(self): return len(rows)
    def __getitem__(self, i):
        r = rows[i]
        if a.pair_rows:   # gated (H41): rows carry sentence PAIRS (zh, zh2) = X premise/hypothesis, (x, x2) = their English
            if a.pair_ph:   # gated (XNLI H194, user idea): single-sentence CLS-MCM inside the NLI pair, clean target
                lg = a.ph_lang if a.ph_lang != "all" else ("en" if np.random.default_rng([a.seed, i, 194]).random() < 0.5 else "x")
                cl, tl = {"en": ("en", "en"), "x": ("x", "x"), "xe": ("x", "en"), "ex": ("en", "x")}[lg]
                P_, H_ = {"en": r["x"], "x": r["zh"]}, {"en": r["x2"], "x": r["zh2"]}
                c_, t_ = (P_[cl], H_[tl]) if a.pair_ph == "p2h" else (H_[cl], P_[tl])
                ti = tok(t_, truncation=True, max_length=a.max_len)["input_ids"]
                return tok(c_, truncation=True, max_length=a.max_len)["input_ids"], ti, [0] * len(ti)
            pc = tok(r["zh"], r["zh2"], truncation=True, max_length=a.max_len)["input_ids"]
            if a.pair_wcs > 0 and a.xview:   # gated (H167): word-level code-switched context, fixed per row unless --dyn_mask
                rw = np.random.default_rng() if a.dyn_mask else np.random.default_rng([a.seed, i, 167])
                sp = " " if r["pair"].split("-")[0] in ("zh", "th") else ""
                def _cs(xs, es, wa):
                    for xa, xb, ea, eb in sorted(wa, reverse=True):   # right to left keeps earlier offsets valid
                        if rw.random() < a.pair_wcs: xs = xs[:xa] + sp + es[ea:eb] + sp + xs[xb:]
                    return xs
                pc = tok(_cs(r["zh"], r["x"], r["wa"]), _cs(r["zh2"], r["x2"], r["wa2"]), truncation=True, max_length=a.max_len)["input_ids"]
            if a.pair_cs > 0 and a.xview:   # gated (H152): code-switched context pair; fixed per row unless --dyn_mask
                rcs = np.random.default_rng() if a.dyn_mask else np.random.default_rng([a.seed, i, 152])
                if rcs.random() < a.pair_cs:
                    pc = tok(r["zh"], r["x2"], truncation=True, max_length=a.max_len)["input_ids"] if rcs.random() < 0.5 else \
                         tok(r["x"], r["zh2"], truncation=True, max_length=a.max_len)["input_ids"]
            if a.pair_mask:   # gated (PAWS-X H114): mask English-pair words at r["x_spans"] (char spans in x) / r["x2_spans"] (in x2); xview -> target mask, mlm -> same EN tokens in the concat
                et = tok(r["x"], r["x2"], truncation=True, max_length=a.max_len, return_offsets_mapping=True); pt = et["input_ids"]
                sel = overlap_tokens(et["offset_mapping"], et.sequence_ids(), r["x_spans"], 0) | overlap_tokens(et["offset_mapping"], et.sequence_ids(), r["x2_spans"], 1)
                if a.xview: return pc, pt, [1 if t in sel else 0 for t in range(len(pt))]
                ids = pc + pt[1:]; selc = {s + len(pc) - 1 for s in sel if s >= 1}
                return ids, [1 if t in selc else 0 for t in range(len(ids))]
            pt = tok(r["x"], r["x2"], truncation=True, max_length=a.max_len)["input_ids"]
            if a.xview and a.xview_swap > 0 and np.random.default_rng([a.seed, i, 164]).random() < a.xview_swap:   # gated (XNLI H164): pair rows, reversed direction
                if a.xview_xmask:   # gated (XNLI H188): mask on the X target pair (same tokenisation as pc)
                    sid = tok(r["zh"], r["zh2"], truncation=True, max_length=a.max_len).sequence_ids(); prem = {t for t, s in zip(pc, sid) if s == 0}
                    m = [1 if (s == 0 or (s == 1 and t in prem)) else 0 for t, s in zip(pc, sid)]
                    if a.xview_xmask == "rand":
                        cand = [j for j, s in enumerate(sid) if s is not None]
                        sel = set(np.random.default_rng([a.seed, i, 188]).choice(cand, sum(m), replace=False).tolist()); m = [1 if j in sel else 0 for j in range(len(pc))]
                    return pt, pc, m
                if a.xview_cons > 1:   # gated (XNLI H181): K target X pairs = own translation + row["xk"] (padded with own if fewer)
                    xs = [pc] + [tok(p_, h_, truncation=True, max_length=a.max_len)["input_ids"] for p_, h_ in r["xk"][:a.xview_cons - 1]]
                    return pt, xs + [pc] * (a.xview_cons - len(xs)), [0] * len(pc)
                return pt, pc, [0] * len(pc)   # context = English pair (clean), target = EMA CLS of the X pair (clean)
            if a.xview: return pc, pt, [0] * len(pt)   # context = X pair (clean), target = EMA CLS of the English pair (clean)
            ids = pc + pt[1:]   # MLM twin: <s> Xp </s></s> Xh </s> Ep </s></s> Eh </s>, standard random 15% (--mask rand15)
            if a.mlm_side in ("en", "x"): ids = pt if a.mlm_side == "en" else pc   # gated (XNLI H191): MLM on the English pair only / the X pair only
            rng = np.random.default_rng() if a.dyn_mask else np.random.default_rng([a.seed, i] + ([EPOCH] if a.fresh_mask and EPOCH > 0 else []))
            cand = [t for t, x in enumerate(ids) if x not in SPECIAL and (a.mlm_side != "xm" or t < len(pc)) and (a.mlm_side != "ex" or t >= len(pc))]   # gated (XNLI H210): "ex" = concat, mask EN-pair tokens only (X pair visible)
            if a.keep_copy:   # gated (WHY-V4): strong content mask on the X pair
                es_ = set(pt) - SPECIAL; hid_ = [t for t in cand if ids[t] not in es_ and ids[t] not in DIGIT_IDS]
                if a.keep_copy in ("flip", "fliprand"): hid_ = [t for t in cand if ids[t] in es_ or ids[t] in DIGIT_IDS]   # gated (WHY-V5)
                if a.keep_copy in ("flipnd", "flipndrand"): hid_ = [t for t in cand if ids[t] in es_]   # gated (WHY-V6)
                if a.keep_copy in ("sdiff", "sdiffrand"):   # gated (WHY-V6): X premise tokens also in the X hypothesis
                    s2_ = [t for t, x in enumerate(pc) if x == tok.sep_token_id]; hs_ = s2_[1] + 1 if len(s2_) >= 3 else len(pc); hy_ = set(pc[hs_:]) - SPECIAL
                    hid_ = [t for t in cand if t < (s2_[0] if s2_ else len(pc)) and ids[t] in hy_]
                sel = set(hid_) if a.keep_copy in ("mask", "flip", "flipnd", "sdiff") else (set(rng.choice(cand, size=len(hid_), replace=False).tolist()) if hid_ else set())
                return ids, [1 if t in sel else 0 for t in range(len(ids))]
            if a.xm_mask == "hn":   # gated (XNLI H269): mask ALL X-hypothesis tokens whose subword id is absent from the X premise (hypothesis-novel content)
                s2_ = [t for t, x in enumerate(pc) if x == tok.sep_token_id]; hs_ = s2_[1] + 1 if len(s2_) >= 3 else len(pc)
                pids_ = set(pc[1:s2_[0]]) if s2_ else set()
                sel = {t for t in range(hs_, len(pc)) if pc[t] not in SPECIAL and pc[t] not in pids_}
                if not sel and cand: sel = {int(rng.choice(cand))}
                return ids, [1 if t in sel else 0 for t in range(len(ids))]
            if a.xm_mask == "nc":   # gated (XNLI H197): count from all X tokens, chosen among non-copyable ones
                k_ = min(max(1, int(round(a.xm_rate * len(cand)))), len(cand)); es_ = set(pt) - SPECIAL; cand = [t for t in cand if ids[t] not in es_]
                sel = set(rng.choice(cand, size=min(k_, len(cand)), replace=False).tolist()) if cand else set()
                return ids, [1 if t in sel else 0 for t in range(len(ids))]   # gated (XNLI H193): "xm" = concat X+EN, mask X-pair tokens only
            if a.xm_wwm and a.mlm_side == "xm" and cand:   # gated (XNLI H268): whole-word units over the X pair
                ps_ = tok.convert_ids_to_tokens([ids[t] for t in cand]); units, cur = [], []
                for t, p_ in zip(cand, ps_):
                    if cur and (p_.startswith("\u2581") or t != cur[-1] + 1): units.append(cur); cur = []
                    cur.append(t)
                if cur: units.append(cur)
                units = [u_ for u in units for u_ in ([u] if len(u) <= 4 else [[t] for t in u])]   # words > 4 pieces (zh/th runs) -> per piece
                k_ = max(1, int(round(a.xm_rate * len(cand)))); sel = set()
                for j in rng.permutation(len(units)):
                    if len(sel) >= k_: break
                    sel.update(units[j])
                return ids, [1 if t in sel else 0 for t in range(len(ids))]
            sel = set(rng.choice(cand, size=min(max(1, int(round((a.xm_rate if a.mlm_side in ("xm", "ex") else 0.15) * len(cand)))), len(cand)), replace=False).tolist()) if cand and a.xm_rate > 0 else set()   # xm_rate 0 (gated, test F): nothing masked
            return ids, [1 if t in sel else 0 for t in range(len(ids))]
        if a.xview:   # gated: two single-sentence views
            rng = np.random.default_rng() if a.dyn_mask else np.random.default_rng([a.seed, i])
            ec = tok(r["zh"], truncation=True, max_length=a.max_len)["input_ids"]
            tg_ = a.xview_tgt if (a.xview_tgt_p >= 1.0 or np.random.default_rng([a.seed, i, 778]).random() < a.xview_tgt_p) else ""   # gated (WHY-R dose)
            if tg_ == "self": return ec, list(ec), [0] * len(ec)   # gated (WHY-R): target = the X sentence itself
            et = tok(rows[SHUF[i]]["x"] if tg_ == "shuf" else r["x"], truncation=True, max_length=a.max_len, return_offsets_mapping=True)
            xs = r["x_spans"] if a.cog_keep >= 1.0 else [sp for sp in r["x_spans"] if rng.random() < a.cog_keep]
            sel = overlap_tokens(et["offset_mapping"], et.sequence_ids(), xs, 0) if (a.xview_mask and a.mask == "cogx") else set()
            if a.xview_r15 and a.xview_mask and a.mask == "rand15":   # gated (2026-12-14): MLM-standard random 15% of target tokens
                cand_ = [t for t, x_ in enumerate(et["input_ids"]) if x_ not in SPECIAL]
                sel = set(rng.choice(cand_, size=max(1, int(round(0.15 * len(cand_)))), replace=False).tolist()) if cand_ else set()
            if a.xview_randx and a.xview_mask and a.mask == "randx":   # gated (H98): rand twin of the xview cogx mask
                sel = overlap_tokens(et["offset_mapping"], et.sequence_ids(), random_matched_spans(r, rng), 0)
            if a.xview_swap > 0 and not sel and rng.random() < a.xview_swap:   # gated: reversed direction (clean target only)
                return et["input_ids"], ec, [0] * len(ec)
            return ec, et["input_ids"], [1 if t in sel else 0 for t in range(len(et["input_ids"]))]
        enc = tok(r["zh"], r["x"], truncation=True, max_length=a.max_len, return_offsets_mapping=True)
        ids, offs, sids = enc["input_ids"], enc["offset_mapping"], enc.sequence_ids()
        rng = np.random.default_rng() if a.dyn_mask else np.random.default_rng([a.seed, i])
        xs = r["x_spans"] if a.cog_keep >= 1.0 else [sp for sp in r["x_spans"] if rng.random() < a.cog_keep]
        if a.mask == "cogx" and a.randx_langs and r["lang"] in a.randx_langs.split(","):   # gated (WHY-7): this language's rows get the randx twin spans
            sel = overlap_tokens(offs, sids, random_matched_spans(r, rng), 1)
        elif a.mask == "cogx" and a.mix_randx > 0 and np.random.default_rng([a.seed, i, 301]).random() < a.mix_randx:   # gated (WHY G): this row gets the randx twin spans (same rng as --mask randx)
            sel = overlap_tokens(offs, sids, random_matched_spans(r, rng), 1)
        elif a.mask == "cogx":
            sel = overlap_tokens(offs, sids, xs, 1)
        elif a.mask == "cogzh":
            sel = overlap_tokens(offs, sids, r["zh_spans"], 0)
        elif a.mask == "randx":
            rs = random_matched_spans(r, rng)
            if a.rand_keep < 1.0: rs = [sp for sp in rs if rng.random() < a.rand_keep]
            sel = overlap_tokens(offs, sids, rs, 1)
        elif a.mask == "cogeither":   # 2026-11-21 gated: per cognate pair, mask EITHER the x copy or the zh copy (coin flip)
            side = [rng.random() < 0.5 for _ in r["x_spans"]]
            sel = overlap_tokens(offs, sids, [s for s, f in zip(r["x_spans"], side) if f], 1) | \
                  overlap_tokens(offs, sids, [s for s, f in zip(r["zh_spans"], side) if not f], 0)
        elif a.mask == "cogboth":   # 2026-11-30 gated (option F): BOTH copies of every cognate pair (x and zh side) -> the target cannot read the partner
            sel = overlap_tokens(offs, sids, xs, 1) | overlap_tokens(offs, sids, r["zh_spans"], 0)
        elif a.mask == "randboth":   # 2026-11-30 gated: control for cogboth - randx on side 1 + length-matched random token windows on side 0
            sel = overlap_tokens(offs, sids, random_matched_spans(r, rng), 1) | random_side0_tokens(offs, sids, r, rng)
        elif a.mask == "randzh":   # 2026-12-02 gated (TyDiQA H76): side-0-only control for cogzh - length-matched random token windows on side 0
            sel = random_side0_tokens(offs, sids, r, rng, free=True)
        elif a.mask == "cograndx":
            sel = overlap_tokens(offs, sids, xs, 1) | overlap_tokens(offs, sids, random_matched_spans(r, rng), 1)
        elif a.mask == "xside15":   # 2026-12-10 gated (user: XNLI's recipe on MLQA's data): XE = random 15% of the side-1 (x: vi/de) tokens, side 0 (zh/en) visible
            cand = [t for t, sid in enumerate(sids) if sid == 1 and ids[t] not in SPECIAL]
            sel = set(rng.choice(cand, size=min(max(1, int(round(0.15 * len(cand)))), len(cand)), replace=False).tolist()) if cand else set()
        else:
            cand = [t for t, x in enumerate(ids) if x not in SPECIAL]
            k = max(1, int(round(0.15 * len(cand))))
            sel = set(rng.choice(cand, size=min(k, len(cand)), replace=False).tolist()) if cand else set()
        if a.extra_x > 0:
            xt = [t for t, sid in enumerate(sids) if sid == 1 and ids[t] not in SPECIAL]
            if xt: sel = set(sel) | set(rng.choice(xt, size=max(1, int(round(a.extra_x * len(xt)))), replace=False).tolist())
        if a.keep_copy:   # gated (WHY-V4): strong content mask on side 1 (passage); visible = ids in side 0 (question) or with a digit
            q_ = {ids[t] for t, sid in enumerate(sids) if sid == 0} - SPECIAL; xt_ = [t for t, sid in enumerate(sids) if sid == 1 and ids[t] not in SPECIAL]
            hid_ = [t for t in xt_ if ids[t] not in q_ and ids[t] not in DIGIT_IDS]
            if a.keep_copy in ("flip", "fliprand"): hid_ = [t for t in xt_ if ids[t] in q_ or ids[t] in DIGIT_IDS]   # gated (WHY-V5)
            if a.keep_copy in ("flipnd", "flipndrand"): hid_ = [t for t in xt_ if ids[t] in q_ and ids[t] not in DIGIT_IDS]   # gated (WHY-V6)
            sel = set(hid_) if a.keep_copy in ("mask", "flip", "flipnd", "sdiff") else (set(rng.choice(xt_, size=len(hid_), replace=False).tolist()) if hid_ else set())
        m = [1 if t in sel else 0 for t in range(len(ids))]
        return ids, m

def _pad(seqs):
    t = torch.full((len(seqs), max(len(x) for x in seqs)), tok.pad_token_id, dtype=torch.long); m = torch.zeros_like(t)
    for j, x in enumerate(seqs): t[j, :len(x)] = torch.tensor(x); m[j, :len(x)] = 1
    return t, m
def collate(batch):
    if a.xview and a.xview_cons > 1:   # gated (XNLI H181): targets padded k-major -> row k*B + b = translation k of item b
        ic, ac = _pad([b[0] for b in batch]); it, at = _pad([b[1][k] for k in range(a.xview_cons) for b in batch])
        return ic, ac, it, at, torch.zeros_like(it)
    if a.xview:
        ic, ac = _pad([b[0] for b in batch]); it, at = _pad([b[1] for b in batch]); mt = torch.zeros_like(it)
        for j, b in enumerate(batch): mt[j, :len(b[2])] = torch.tensor(b[2])
        return ic, ac, it, at, mt
    L = max(len(b[0]) for b in batch)
    ids = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    msk = torch.zeros((len(batch), L), dtype=torch.long)
    for j, (x, m) in enumerate(batch):
        ids[j, :len(x)] = torch.tensor(x); att[j, :len(x)] = 1; msk[j, :len(m)] = torch.tensor(m)
    return ids, att, msk

base = AutoModel.from_pretrained(a.init, add_pooling_layer=False)
if a.enc_dropout >= 0:   # ported: also copied into the target by JEPA deepcopy; target_eval covers the target anyway
    _DROP0 = (base.config.hidden_dropout_prob, base.config.attention_probs_dropout_prob)
    base = AutoModel.from_pretrained(a.init, add_pooling_layer=False, hidden_dropout_prob=a.enc_dropout, attention_probs_dropout_prob=a.enc_dropout)
def save_enc(d_):   # restore XLM-R dropout in the saved config so the finetune is unchanged (no-op when enc_dropout is unset)
    if a.enc_dropout >= 0: model.encoder.config.hidden_dropout_prob, model.encoder.config.attention_probs_dropout_prob = _DROP0
    model.encoder.save_pretrained(d_); tok.save_pretrained(d_)
    if a.enc_dropout >= 0: model.encoder.config.hidden_dropout_prob = model.encoder.config.attention_probs_dropout_prob = a.enc_dropout
H = base.config.hidden_size
if a.obj in ("mlm", "ctr"):   # ctr: MLMJEPA shell = encoder (+ MLM head, used only with --ctr_mlm)
    model = MLMJEPA(base, vocab_size=base.config.vocab_size, hidden_size=H, use_cls=True,
                    bert_head=True, pretrained_head_from=BASE, head_any=True).to(dev)
else:
    model = JEPA(base, hidden_size=H, pred_hid=512, ema_decay=0.996, use_cls=(a.obj == "jcls"), inv_weight=a.inv_weight, target_center=a.target_center, target_avg_layers=a.target_avg_layers, **({} if not a.target_inorm else dict(target_inorm=True)), target_layer=a.target_layer, ctx_layer=a.ctx_layer, predictor_type=a.predictor,
                 std_weight=a.std_weight, cov_weight=a.cov_weight, knn_weight=a.knn, pred_max_length=(256 if a.obj == "jcls" or a.mlm_side in ("xm", "ex", "both") or a.pair_mask else a.max_len), target_pool=a.target_pool, **({} if a.pred_dropout < 0 else dict(pred_dropout=a.pred_dropout)), **({} if a.pred_layers <= 0 else dict(pred_num_layers=a.pred_layers)),   # 2026-12-08 (XNLI H244): + pair_mask (concat rows reach 255 tokens; jtok + pair_mask used to crash) - no previously-working config changes
                 **({} if a.target_num_masks <= 1 else dict(target_num_masks=a.target_num_masks, mask_ratio=0.15,
                    mask_token_id=tok.mask_token_id, special_token_ids=tuple(SPECIAL)))).to(dev)
if a.xview_cons > 1: model.target_group = a.xview_cons   # gated (XNLI H181): JEPA.forward averages the K target CLS per item
model.train()
if a.target_eval and a.obj not in ("mlm", "ctr"): model.target_encoder.eval()

if a.group_batches:   # gated (PAWS-X H118): batches = whole groups of same-language pair rows linked by a shared English sentence (x or x2)
    class _GroupBatches:
        def __init__(self):
            par = list(range(len(rows)))
            def f(i):
                while par[i] != i: par[i] = par[par[i]]; i = par[i]
                return i
            first = {}
            for i, r in enumerate(rows):
                for s in (r["x"], r["x2"]):
                    k = (r["pair"], s)
                    if k in first: par[f(i)] = f(first[k])
                    else: first[k] = i
            g = {}
            for i in range(len(rows)): g.setdefault(f(i), []).append(i)
            self.groups = list(g.values()); self.ep = 0
            print(f"group_batches: {len(self.groups)} groups, {sum(len(x) for x in self.groups if len(x) > 1)} rows in groups >= 2", flush=True)
        def _batches(self):
            rr = random.Random(a.seed + self.ep); gs = [list(x) for x in self.groups]; rr.shuffle(gs)
            flat = [i for x in gs for i in (rr.shuffle(x) or x)]
            out = [flat[j:j + a.bs] for j in range(0, len(flat) - a.bs + 1, a.bs)]; rr.shuffle(out); return out
        def __iter__(self):
            out = self._batches(); self.ep += 1; return iter(out)
        def __len__(self): return len(rows) // a.bs
    dl = torch.utils.data.DataLoader(DS(), batch_sampler=_GroupBatches(), collate_fn=collate, num_workers=4)
else:
    dl = torch.utils.data.DataLoader(DS(), batch_size=a.bs, shuffle=True, collate_fn=collate, num_workers=4,
                                     generator=torch.Generator().manual_seed(a.seed), drop_last=True)
total = len(dl) * a.epochs
lr_pred = float(max(2e-4, min(5e-4, 5e-4 * math.sqrt(4000 / max(1, total)))))    # repo's auto_lr_pred
lr_pred *= a.lr_pred_mult   # gated (H253); 1.0 = unchanged
opt, sch = build_optimizer_and_scheduler(model, lr_pred=lr_pred, lr_enc=a.lr, total_steps=total, **({"enc_delay_steps": a.pred_warmup} if a.pred_warmup > 0 else {}),
                                         model_type=("mlm" if a.obj in ("mlm", "ctr") else "jepa"))
print(f"steps={total} lr_enc={a.lr} lr_pred={lr_pred:.2e}", flush=True)
if a.log_tsig:   # gated DIAG (WHY H): fixed probe batch = 64 rows (rng [seed, 302]); masks = this run's mask and the randx twin; read-only
    _pi = np.random.default_rng([a.seed, 302]).choice(len(rows), 64, replace=False).tolist(); _ds = DS()
    _pc = collate([_ds[i] for i in _pi]); _pr = []
    for i in _pi:
        _e = tok(rows[i]["zh"], rows[i]["x"], truncation=True, max_length=a.max_len, return_offsets_mapping=True)
        _s = overlap_tokens(_e["offset_mapping"], _e.sequence_ids(), random_matched_spans(rows[i], np.random.default_rng([a.seed, i])), 1)
        _pr.append((_e["input_ids"], [1 if t in _s else 0 for t in range(len(_e["input_ids"]))]))
    _pr = collate(_pr); _tsig_prev = None
    def _tsig(step_):
        global _tsig_prev
        ids_, att_, mc_ = (x_.to(dev) for x_ in _pc); mr_ = _pr[2].to(dev)
        cl_ = {"input_ids": ids_, "attention_mask": att_}
        was = model.training; model.eval()
        with torch.no_grad():   # fp32 on purpose: bf16 rounds the per-100-step teacher drift to 0
            _, p_, tm_ = model(cl_, {"input_ids": ids_.masked_fill(mc_.bool(), tok.mask_token_id), "attention_mask": att_})
            _, _, tc_ = model(cl_, cl_)
            _, _, tr_ = model(cl_, {"input_ids": ids_.masked_fill(mr_.bool(), tok.mask_token_id), "attention_mask": att_})
        model.train(was)
        if a.target_eval: model.target_encoder.eval()
        f_ = lambda u, v: torch.nn.functional.cosine_similarity(u.float().squeeze(1), v.float().squeeze(1), dim=-1)
        st_ = {"sig_mask": float((1 - f_(tm_, tc_)).mean()), "sig_rand": float((1 - f_(tr_, tc_)).mean()),
               "drift": float((1 - f_(tm_, _tsig_prev)).mean()) if _tsig_prev is not None else float("nan"),
               "pred_cos": float(f_(p_, tm_).mean()), "pred_gap": float((f_(p_, tm_) - f_(p_, tc_)).mean())}
        _tsig_prev = tm_.detach().clone(); print("tsig", step_, json.dumps({k: float(f"{v:.6e}") for k, v in st_.items()}), flush=True)
    _tsig(0)

V = base.config.vocab_size
log, step, t0, n_masked, n_tok = [], 0, time.time(), 0, 0
for ep in range(a.epochs):
    EPOCH = ep   # gated use only (H198 --fresh_mask)
    if a.obj not in ("mlm", "ctr"):
        model.ema_decay = a.ema_const if a.ema_const > 0 else model.get_ema_decay(ep, a.epochs)
    run, cnt = 0.0, 0
    for bt in dl:
        if a.xview: ids, att, tid, tat, msk = (x_.to(dev) for x_ in bt)
        else: ids, att, msk = (x_.to(dev) for x_ in bt); tid, tat = ids, att
        n_masked += int(msk.sum()); n_tok += int(tat.sum())
        if msk.sum() == 0 and a.obj not in ("jcls", "ctr") and not (a.obj == "jtok" and a.jtok_dir == "cm" and (a.xm_rate == 0 or a.cog_keep == 0)):   # last clause gated (2026-12-14 test F)
            continue
        masked_ids = tid.masked_fill(msk.bool(), tok.mask_token_id)
        clean = {"input_ids": ids, "attention_mask": att}
        with amp.autocast("cuda", dtype=torch.bfloat16):
            if a.obj == "jtok" and a.jtok_dir:   # gated 2026-12-07 (H216, user): student CLEAN, EMA teacher MASKED (train_ssl.py design)
                pos_ = {"cm": att.float(), "cmm": msk.float(), "cmu": att.float() * (1 - msk.float())}[a.jtok_dir]
                loss, _, _ = model(clean, {"input_ids": masked_ids, "attention_mask": att}, pos_)
            elif a.obj == "jtok" and a.jtok_corrupt:   # gated (H255): student MASKED with 80/10/10, teacher UNMASKED, loss at all hidden positions
                r = torch.rand(tid.shape, device=dev); sel = msk.bool(); inp = tid.clone()
                inp[sel & (r < 0.8)] = tok.mask_token_id
                rnd = sel & (r >= 0.8) & (r < 0.9); inp[rnd] = torch.randint(V, (int(rnd.sum()),), device=dev)
                loss, _, _ = model({"input_ids": inp, "attention_mask": att}, clean, msk.float())
            elif a.obj == "jtok" and a.jtok_tgt_xonly:   # gated (H264): student MASKED sees X+EN; teacher UNMASKED sees the X pair only
                e2 = (tid == tok.sep_token_id).long(); enp = ((e2.cumsum(1) - e2) >= 3).long()   # after the X pair's 3rd </s> = EN pair
                loss, _, _ = model({"input_ids": masked_ids, "attention_mask": att}, {"input_ids": ids, "attention_mask": att * (1 - enp)}, msk.float())
            elif a.obj == "jtok":
                loss, _, _ = model({"input_ids": masked_ids, "attention_mask": att}, clean, msk.float())
            elif a.obj == "ctr":   # gated (2026-12-14, WHY baseline): InfoXLM-XLCo / LaBSE-style in-batch translation ranking on the CLS of X alone vs EN alone
                zc = torch.nn.functional.normalize(model.encoder(input_ids=ids, attention_mask=att).last_hidden_state[:, 0].float(), dim=-1)
                xc = torch.nn.functional.normalize(model.encoder(input_ids=tid, attention_mask=tat).last_hidden_state[:, 0].float(), dim=-1)
                lg_ = zc @ xc.T / a.ctr_tau; lab_ = torch.arange(lg_.shape[0], device=dev)
                loss = (torch.nn.functional.cross_entropy(lg_, lab_) + torch.nn.functional.cross_entropy(lg_.T, lab_)) / 2
                if a.ctr_mlm > 0:   # + MLM on the concat <s> X </s></s> EN </s> (InfoXLM = MLM/TLM + XLCo)
                    ci_, ca_ = _pad([ids[j, :int(att[j].sum())].tolist() + tid[j, 1:int(tat[j].sum())].tolist() for j in range(ids.shape[0])])
                    ci_, ca_ = ci_.to(dev), ca_.to(dev)
                    sel_ = ca_.bool() & (ci_ != tok.cls_token_id) & (ci_ != tok.sep_token_id) & (torch.rand(ci_.shape, device=dev) < 0.15)
                    r_ = torch.rand(ci_.shape, device=dev); inp_ = ci_.clone(); inp_[sel_ & (r_ < 0.8)] = tok.mask_token_id
                    rnd_ = sel_ & (r_ >= 0.8) & (r_ < 0.9); inp_[rnd_] = torch.randint(V, (int(rnd_.sum()),), device=dev)
                    l_mlm, _, _ = model({"input_ids": inp_, "attention_mask": ca_}, {"input_ids": ci_.masked_fill(~sel_, -100), "attention_mask": ca_},
                                        sel_.float(), ignore_index=-100, sparse_loss=True)
                    loss = loss + a.ctr_mlm * l_mlm
            elif a.obj == "jcls":
                loss, _, _ = model(clean, {"input_ids": masked_ids, "attention_mask": tat}, (msk.float() if a.target_pool == "masked" else None))
            else:
                r = torch.rand(ids.shape, device=dev)
                inp = ids.clone()
                sel = msk.bool()
                inp[sel & (r < 0.8)] = tok.mask_token_id
                rnd = sel & (r >= 0.8) & (r < 0.9)
                inp[rnd] = torch.randint(V, (int(rnd.sum()),), device=dev)
                labels = ids.masked_fill(~sel, -100)
                loss, _, _ = model({"input_ids": inp, "attention_mask": att},
                                   {"input_ids": labels, "attention_mask": att}, msk.float(),
                                   ignore_index=-100, sparse_loss=True)
        if a.grad_share and step % a.grad_share == 0:   # gated (XNLI H221): per-term gradient norms on the student encoder + cos(inv, knn)
            import jepa_humor.jepa as _jg; ep_ = [q for q in model.encoder.parameters() if q.requires_grad]; gv_ = {}
            for k_, v_ in _jg.GPARTS.items():
                if torch.is_tensor(v_) and v_.requires_grad:
                    gv_[k_] = torch.cat([(x.float() if x is not None else torch.zeros_like(q, dtype=torch.float)).reshape(-1)
                                         for x, q in zip(torch.autograd.grad(v_, ep_, retain_graph=True, allow_unused=True), ep_)])
            cs_ = float(torch.nn.functional.cosine_similarity(gv_["inv"], gv_["knn"], dim=0)) if "inv" in gv_ and "knn" in gv_ else float("nan")
            print("gradnorm", {k: round(float(v.norm()), 6) for k, v in gv_.items()}, f"cos(inv,knn) {cs_:.3f}",
                  "value", {k: round(float(v), 4) for k, v in _jg.GPARTS.items() if torch.is_tensor(v)}, flush=True); del gv_   # 2026-12-09 H289: + term values (diag print only)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if a.layer_upd_mult:   # gated (XNLI H271): per-layer update scaling of the student encoder
            _lm = [(float(m_), [q for q in model.encoder.encoder.layer[int(l_)].parameters() if q.requires_grad]) for l_, m_ in (x_.split(":") for x_ in a.layer_upd_mult.split(","))]
            _lold = [[q.detach().clone() for q in qs] for _, qs in _lm]
        if a.emb_lr_mult != 1.0:   # gated H70: exact lr multiplier for the embedding block (Adam is scale-invariant, so scale the update, not the grad)
            _emb = [q for q in model.encoder.embeddings.parameters() if q.requires_grad]; _old = [q.detach().clone() for q in _emb]
        opt.step(); sch.step()
        if a.layer_upd_mult:
            with torch.no_grad():
                for (m_, qs), olds in zip(_lm, _lold):
                    for q, o in zip(qs, olds): q.copy_(o + m_ * (q - o))
        if a.emb_lr_mult != 1.0:
            with torch.no_grad():
                for q, o in zip(_emb, _old): q.copy_(o + a.emb_lr_mult * (q - o))
        if a.obj not in ("mlm", "ctr"):
            model.update_target()
        step += 1; run += float(loss); cnt += 1
        if a.log_tsig and step % a.log_tsig == 0: _tsig(step)   # gated DIAG (WHY H)
        if a.save_fracs and step in {int(float(f) * total) for f in a.save_fracs.split(",")}:
            d_ = f"{a.out}/encoder_f{int(round(100 * step / total)):02d}"; os.makedirs(d_, exist_ok=True)
            save_enc(d_)
        if step % 200 == 0:
            if a.log_parts:
                import jepa_humor.jepa as _jj; print("parts", {k: round(float(v), 4) for k, v in _jj.PARTS.items()}, flush=True)
            print(f"ep{ep} step {step}/{total} loss {run/cnt:.4f} masked/tok {n_masked/max(1,n_tok):.3f} "
                  f"{(time.time()-t0)/step:.3f}s/step", flush=True)
    log.append({"epoch": ep, "loss": run / max(1, cnt)})
    print(f"[epoch {ep}] loss {run/max(1,cnt):.4f}", flush=True)

os.makedirs(a.out, exist_ok=True)
save_enc(f"{a.out}/encoder")
if a.save_head and a.obj == "mlm":   # 2026-12-10 gated DIAG (default 0 = unchanged)
    torch.save({"transform": model.mlm_transform.state_dict(), "bias": model.mlm_bias.detach().cpu()}, f"{a.out}/mlm_head.pt")
if a.save_target and a.obj != "mlm":   # gated (default 0 = unchanged): also save the EMA target encoder (XLM-R dropout restored in its config)
    _t = model.target_encoder
    if a.enc_dropout >= 0: _t.config.hidden_dropout_prob, _t.config.attention_probs_dropout_prob = _DROP0
    _t.save_pretrained(f"{a.out}/target_encoder"); tok.save_pretrained(f"{a.out}/target_encoder")
json.dump({"args": vars(a), "epochs": log, "masked_frac": n_masked / max(1, n_tok), "steps": step,
           "minutes": (time.time() - t0) / 60}, open(f"{a.out}/pretrain.json", "w"), indent=1)
print("saved", a.out, flush=True)
