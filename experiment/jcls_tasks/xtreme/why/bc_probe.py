"""Tests B and C (WHY_EXPERIMENTS.md): what does the mask change inside the encoder? No training of the encoders; held-out rows only.
Encoders: base XLM-R, MCM random (rand), MCM mask (mask) of one pair. Input = the pretraining format <s> zh </s></s> x </s>, last layer.
B  sensitivity: sens = 1 - cos(CLS(clean), CLS(masked)) for
     tgt  = the targeted spans (mq: cognates; ty: crand content words)      rnd = randx twin of tgt (same count/lengths, other words)
     both = tgt AND each cognate's visible partner (mq: zh_spans)           qov / qov_both (ty only) = question-overlap words, without /
                                                                               with their question copy also masked
   recovery = sens(both) - sens(tgt): how much the CLS leans on the visible partner to cover the hole.
C1 content probe: ridge map CLS(clean) -> mean base-XLM-R input embedding of the tgt (or rnd) words; rows split even/odd; test top-1
   retrieval among all test rows' targets (chance 1/n) = does the summary hold WHICH words the mask hides.
C2 link: input with tgt masked (partner visible); the masked span's mean hidden state; top-1 = its nearest side-0 token lies inside
   the partner span (mq: cognate partner; ty: question copy of a question-overlap word, using the qov mask). Chance reported.
PRE-REGISTERED readings (written before any number, mask - rand differences with 95% bootstrap CIs over rows):
   RECOVER : sens(tgt) mask < rand  AND  recovery mask > rand  AND  C2 link mask > rand
   IGNORE  : sens(tgt) mask < rand  AND  recovery mask <= rand  AND  C1 tgt-probe mask < rand
   SALIENCE: sens(tgt) mask > rand  AND  C1 tgt-probe mask > rand
   NONE    : every mask - rand CI contains 0 -> the mask does not change the representation (story falls back to data exposure)
Usage: python bc_probe.py ty|mq  -> why/res/bc_<pair>.json"""
import sys, json, os, numpy as np, torch
os.environ.setdefault("HF_HOME", "/tmp/tudao/hf_home"); os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import AutoTokenizer, AutoModel
from why_common import PAIRS, BASE, W, overlap_tokens, random_matched_spans, boot_ci
pair = sys.argv[1]; C = PAIRS[pair]; dev = "cuda"
tok = AutoTokenizer.from_pretrained(BASE)
rows = [json.loads(l) for l in open(C["heldout"])][:int(os.environ.get("WHY_MAXROWS", "0")) or None]   # WHY_MAXROWS: smoke test only
emb0 = AutoModel.from_pretrained(BASE).get_input_embeddings().weight.detach().float()   # fixed external word vectors for C1

def enc(r, s1=(), s0=()):
    e = tok(r["zh"], r["x"], truncation=True, max_length=128, return_offsets_mapping=True); sid = e.sequence_ids()
    sel = overlap_tokens(e["offset_mapping"], sid, list(s1), 1) | overlap_tokens(e["offset_mapping"], sid, list(s0), 0)
    return e["input_ids"], sel, e["offset_mapping"], sid
V = {}   # variant -> list of (ids, masked positions)
for i, r in enumerate(rows):
    rnd = random_matched_spans(r, np.random.default_rng([42, i]))
    vs = {"tgt": (r["x_spans"], ()), "rnd": (rnd, ())}
    if pair == "mq": vs["both"] = (r["x_spans"], r["zh_spans"])
    else: vs["qov"] = (r["qov_spans"], ()); vs["qov_both"] = (r["qov_spans"], r["qov_partner"])
    for k, (s1, s0) in vs.items(): V.setdefault(k, []).append(enc(r, s1, s0))
clean = [v[0] for v in V["tgt"]]

@torch.no_grad()
def run(model, seqs, sel=None, bs=64):
    """CLS per row; with sel also the hidden states (for C2)."""
    cls, hid = [], []
    for j in range(0, len(seqs), bs):
        b = seqs[j:j + bs]; L = max(map(len, b)); ids = torch.full((len(b), L), tok.pad_token_id); att = torch.zeros_like(ids)
        for k, x in enumerate(b): ids[k, :len(x)] = torch.tensor(x); att[k, :len(x)] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).last_hidden_state.float().cpu()
        cls.append(h[:, 0])
        if sel is not None: hid += [h[k, :len(x)] for k, x in enumerate(b)]
    return torch.cat(cls), hid
def masked(variant): return [[tok.mask_token_id if t in s else x for t, x in enumerate(ids)] for ids, s, _, _ in V[variant]]
def word_target(variant):
    """mean base input embedding of the masked x-side tokens per row (None if nothing masked)"""
    out = []
    for ids, s, _, sid in V[variant]:
        t = [ids[p] for p in s if sid[p] == 1]; out.append(emb0[t].mean(0) if t else None)
    return out
def ridge_top1(Xf, Y):
    ok = [k for k, y in enumerate(Y) if y is not None]; Xf = Xf[ok]; Y = torch.stack([Y[k] for k in ok])
    tr = torch.arange(len(ok)) % 2 == 0; te = ~tr
    mu, sd = Xf[tr].mean(0), Xf[tr].std(0) + 1e-6; Z = (Xf - mu) / sd; ym = Y[tr].mean(0)
    A = Z[tr]; Wt = torch.linalg.solve(A.T @ A + 100.0 * torch.eye(A.shape[1]), A.T @ (Y[tr] - ym))
    Pt = torch.nn.functional.normalize(Z[te] @ Wt + ym, dim=1); Yt = torch.nn.functional.normalize(Y[te], dim=1)
    hit = ((Pt @ Yt.T).argmax(1) == torch.arange(len(Yt))).float().numpy()
    return hit, 1.0 / len(Yt)
def link(hid, variant_s1, partner_key):
    """C2 per span: nearest side-0 token of the masked span's mean hidden state lies inside its partner span."""
    hits, chance = [], []
    for i, r in enumerate(rows):
        ids, _, off, sid = V["tgt" if partner_key == "zh_spans" else "qov"][i]
        side0 = [t for t, s_ in enumerate(sid) if s_ == 0]
        if not side0: continue
        for (a, b), (c, d) in zip(r[variant_s1], r[partner_key]):
            span = sorted(overlap_tokens(off, sid, [[a, b]], 1)); part = overlap_tokens(off, sid, [[c, d]], 0)
            if not span or not part: continue
            v = torch.nn.functional.normalize(hid[i][span].mean(0), dim=0); cand = torch.nn.functional.normalize(hid[i][side0], dim=1)
            hits.append(float(side0[int((cand @ v).argmax())] in part)); chance.append(len(part) / len(side0))
    return np.array(hits), float(np.mean(chance))

ENC = {"base": BASE, "rand": C["rand"], "mask": C["mask"]}; R = {}; PER = {}
for name, path in ENC.items():
    m = AutoModel.from_pretrained(path, add_pooling_layer=False).to(dev).eval()
    c0, _ = run(m, clean); res, per = {}, {}
    for k in V:
        ck, hid = run(m, masked(k), sel=True if k in ("tgt", "qov") else None)
        s = (1 - torch.nn.functional.cosine_similarity(c0, ck, dim=1)).numpy(); per[f"sens_{k}"] = s; res[f"sens_{k}"] = float(s.mean())
        if k == "tgt" and pair == "mq": h, ch = link(hid, "x_spans", "zh_spans"); per["link"] = h; res["link_top1"] = float(h.mean()); res["link_chance"] = ch
        if k == "qov": h, ch = link(hid, "qov_spans", "qov_partner"); per["link"] = h; res["link_top1"] = float(h.mean()); res["link_chance"] = ch
    both = "both" if pair == "mq" else "qov_both"; one = "tgt" if pair == "mq" else "qov"
    per["recovery"] = per[f"sens_{both}"] - per[f"sens_{one}"]; res["recovery"] = float(per["recovery"].mean())
    for k in ("tgt", "rnd"):
        h, ch = ridge_top1(c0, word_target(k)); per[f"probe_{k}"] = h; res[f"probe_{k}_top1"] = float(h.mean()); res["probe_chance"] = ch
    res["masked_tokens_per_row"] = {k: float(np.mean([len(s) for _, s, _, _ in V[k]])) for k in V}
    R[name], PER[name] = res, per; print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)
    del m; torch.cuda.empty_cache()
D = {}
for k in PER["mask"]:
    a, b = PER["mask"][k], PER["rand"][k]
    if len(a) == len(b): d = a - b; D[k] = dict(mask_minus_rand=float(d.mean()), ci=boot_ci(d))
reading = []
st, rc, lk, pt = (D.get(k, {}).get("ci", [0, 0]) for k in ("sens_tgt", "recovery", "link", "probe_tgt"))
if st[1] < 0 and rc[0] > 0 and lk[0] > 0: reading.append("RECOVER")
if st[1] < 0 and rc[1] <= 0 and pt[1] < 0: reading.append("IGNORE")
if st[0] > 0 and pt[0] > 0: reading.append("SALIENCE")
if all(v["ci"][0] <= 0 <= v["ci"][1] for v in D.values()): reading.append("NONE")
out = dict(pair=pair, n_rows=len(rows), encoders=ENC, results=R, mask_minus_rand=D, reading=reading or ["MIXED (no pre-registered pattern)"])
json.dump(out, open(f"{W}/res/bc_{pair}" + ("_smoke" if os.environ.get("WHY_MAXROWS") else "") + ".json", "w"), indent=1); print(json.dumps(D, indent=1)); print("READING", out["reading"])
