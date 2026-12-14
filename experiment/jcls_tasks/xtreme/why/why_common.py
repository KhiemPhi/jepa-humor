"""Shared pieces for the WHY experiments (see WHY_EXPERIMENTS.md). 2026-12-14.
Pairs = the two MCM mask-vs-random pairs whose gain we want to explain. All encoders are student encoders saved by pretrain_x.py."""
import json, re, string, collections, numpy as np, torch

CKX = "/tmp/tudao/jcls_tasks/ck_xtreme"; CKW = "/tmp/tudao/jcls_tasks/ck_why"
X = "/home/tudao/jepa-humor/experiment/jcls_tasks/xtreme"; W = f"{X}/why"
S = "/home/tudao/jepa-humor/experiment/master_xlm/sinoxenic"
PAIRS = {
    # TyDiQA: MCM content-word mask (crand) vs MCM random, same rows (tydiqa_qovC), EMA .998, 4 ep
    "ty": dict(mask=f"{CKX}/xt_qa_tyC4m8_te/encoder", rand=f"{CKW}/ty_rand/encoder",
               mask_args=f"{X}/results/xt_qa_tyC4m8_te/pretrain.json", rand_args=f"{X}/results/xt_qarx_tyC4m8_te/pretrain.json",
               heldout=f"{W}/data/ty_dev_rows.jsonl"),
    # MLQA: MCM cognate mask vs MCM random, same rows (mlqa_pairs_dense_1way), EMA .998, 2 ep
    "mq": dict(mask=f"{CKX}/xt_qa_cpo998_te/encoder", rand=f"{CKX}/xt_qarx_cpo998_te/encoder",
               mask_args=f"{X}/results/xt_qa_cpo998_te/pretrain.json", rand_args=f"{X}/results/xt_qarx_cpo998_te/pretrain.json",
               heldout=f"{W}/data/mq_xnli_rows.jsonl"),
}
BASE = "FacebookAI/xlm-roberta-base"
P = set(string.punctuation) | set("«»“”‘’،؟।–—")

def overlap_tokens(offsets, seq_ids, spans, side):
    """= pretrain_x.overlap_tokens: token positions of `side` that touch any char span."""
    out = set()
    for t, ((s, e), sid) in enumerate(zip(offsets, seq_ids)):
        if sid != side or e <= s: continue
        for a_, b_ in spans:
            if s < b_ and e > a_: out.add(t); break
    return out

def random_matched_spans(r, rng):
    """= pretrain_x.random_matched_spans (the randx mask): same number/unit-lengths of x-side spans as r['x_spans'], random positions,
    never on a (held) x_spans unit."""
    units = r["x_units"]; blocked = set()
    for s, e in r["x_spans"] + r.get("held_x_spans", []):
        for i, (us, ue, _) in enumerate(units):
            if us < e and ue > s: blocked.add(i)
    lens = [sum(1 for us, ue, _ in units if us < e and ue > s) for s, e in r["x_spans"]]
    out = []
    for n in lens:
        starts = [i for i in range(len(units) - n + 1)
                  if all((i + k) not in blocked and units[i + k][2] - units[i][2] == (k if r["lang"] == "vi" else 0) for k in range(n))]
        if not starts: continue
        i = starts[rng.integers(len(starts))]; blocked.update(range(i, i + n)); out.append([units[i][0], units[i + n - 1][1]])
    return out

def encode_row(tok, r, spans, max_len=128):
    """Pretraining input format (pretrain_x, xview 0): <s> zh </s></s> x </s>; returns (clean ids, masked ids, #masked)."""
    enc = tok(r["zh"], r["x"], truncation=True, max_length=max_len, return_offsets_mapping=True)
    ids = enc["input_ids"]; sel = overlap_tokens(enc["offset_mapping"], enc.sequence_ids(), spans, 1)
    return ids, [tok.mask_token_id if t in sel else x for t, x in enumerate(ids)], len(sel)

@torch.no_grad()
def cls_batch(model, tok, seqs, dev="cuda", bs=64):
    out = []
    for i in range(0, len(seqs), bs):
        b = seqs[i:i + bs]; L = max(map(len, b))
        ids = torch.full((len(b), L), tok.pad_token_id); att = torch.zeros_like(ids)
        for j, x in enumerate(b): ids[j, :len(x)] = torch.tensor(x); att[j, :len(x)] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).last_hidden_state[:, 0]
        out.append(h.float().cpu())
    return torch.cat(out)

def boot_ci(x, n=2000, seed=42):
    x = np.asarray(x); rng = np.random.default_rng(seed)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]; return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

def norm_words(s): return "".join(c for c in s.lower() if c not in P).split()
def f1(p, g):
    p, g = norm_words(p), norm_words(g); c = sum((collections.Counter(p) & collections.Counter(g)).values())
    if not p or not g: return float(p == g)
    if c == 0: return 0.0
    pr, rc = c / len(p), c / len(g); return 2 * pr * rc / (pr + rc)
