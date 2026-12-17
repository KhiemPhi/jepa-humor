"""XTREME retrieval (no fine-tuning), protocol of google-research/xtreme evaluate_retrieval.py / utils_retrieve.py:
mean pooling over all tokens incl. <s></s> of one hidden layer, cosine, max_len 512.
  Tatoeba : google/xtreme tatoeba.<l> (36 langs), xx->en nearest neighbour accuracy.
  BUCC2018: de/fr/ru/zh-en, raw corpora (comparable.lisn.upsaclay.fr). dev = sample, test = training (as XTREME).
            Mining = LASER margin ratio, k=4, both directions, 'max' strategy (sorted, greedy one-to-one),
            threshold chosen on dev gold (bucc_optimize) and applied to test; F1 on test.
Layers reported: mean_L7 (headline, user 2026-11-27: XTREME protocol, middle layer of XLM-R base), mean_L8, cls_L12.
Usage: xtreme_retrieval.py NAME=ENCODER_DIR [--skip_bucc]"""
import json, os, sys, time
import numpy as np, torch
from torch import amp
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel
OUT = "/home/tudao/jepa-humor/experiment/jcls_tasks/xtreme/results"
BUCC = "/tmp/tudao/xtreme_raw/bucc_x"
T36 = "afr ara bul ben deu ell spa est eus pes fin fra heb hin hun ind ita jpn jav kat kaz kor mal mar nld por rus swh tam tel tha tgl tur urd vie cmn".split()
POOL = {"mean_L7": (7, "mean"), "mean_L8": (8, "mean"), "cls_L12": (12, "cls")}
tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base")

def embed(m, sents, bs=128):
    order = np.argsort([-len(s) for s in sents]); out = {k: np.zeros((len(sents), 768), np.float32) for k in POOL}
    for i in range(0, len(sents), bs):
        ix = order[i:i + bs]; b = tok([sents[j] for j in ix], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
        with torch.no_grad(), amp.autocast("cuda", dtype=torch.bfloat16):
            hs = m(**b, output_hidden_states=True).hidden_states
        am = b["attention_mask"].unsqueeze(-1).float()
        for k, (L, pt) in POOL.items():
            h = hs[L].float(); v = h[:, 0] if pt == "cls" else (h * am).sum(1) / am.sum(1)
            out[k][ix] = torch.nn.functional.normalize(v, dim=-1).cpu().numpy()
    return out

def knn(x, y, k):   # cosine top-k of each row of x among y (both L2-normalised), on GPU in chunks
    Y = torch.from_numpy(y).cuda().half(); S, I = [], []
    for i in range(0, len(x), 4096):
        s = torch.from_numpy(x[i:i + 4096]).cuda().half() @ Y.T; v, j = s.topk(k, dim=1); S.append(v.float().cpu()); I.append(j.cpu())
    return torch.cat(S).numpy(), torch.cat(I).numpy()

def mine(x, y, k=4):
    """LASER/XTREME mine_bitext, margin=ratio, retrieval='max': candidates from both directions, score = cos / mean(knn means)."""
    xs, xi = knn(x, y, k); ys, yi = knn(y, x, k)
    xm, ym = xs.mean(1), ys.mean(1)
    fs = xs / ((xm[:, None] + ym[xi]) / 2); bs_ = ys / ((ym[:, None] + xm[yi]) / 2)   # margin ratio of every candidate
    fj, bj = fs.argmax(1), bs_.argmax(1)   # best candidate per query in each direction (mine_bitext 'max')
    ar_x, ar_y = np.arange(len(x)), np.arange(len(y))
    allc = sorted([(float(fs[a_, fj[a_]]), int(a_), int(xi[a_, fj[a_]])) for a_ in ar_x] +
                  [(float(bs_[b_, bj[b_]]), int(yi[b_, bj[b_]]), int(b_)) for b_ in ar_y], reverse=True)
    seen_a, seen_b, out = set(), set(), []
    for s, a_, b_ in allc:
        if a_ not in seen_a and b_ not in seen_b: seen_a.add(a_); seen_b.add(b_); out.append((s, a_, b_))
    return out

def load_bucc(l, sp):
    def rd(f):
        ids, txt = [], []
        for line in open(f, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if len(p) == 2: ids.append(p[0]); txt.append(p[1])
        return ids, txt
    si, st = rd(f"{BUCC}/{l}-en.{sp}.{l}"); ti, tt = rd(f"{BUCC}/{l}-en.{sp}.en")
    gold = {tuple(line.split()) for line in open(f"{BUCC}/{l}-en.{sp}.gold")}
    # XTREME dedups identical sentences: keep the first id of each text; a mined text pair counts for every id pair with that text
    return si, st, ti, tt, gold

def bucc_pairs(mined, si, st, ti, tt):
    us, ut = sorted(set(st)), sorted(set(tt))
    s2ids, t2ids = {}, {}
    for i, t in zip(si, st): s2ids.setdefault(t, []).append(i)
    for i, t in zip(ti, tt): t2ids.setdefault(t, []).append(i)
    return [(s, [(a_, b_) for a_ in s2ids[us[x]] for b_ in t2ids[ut[y]]]) for s, x, y in mined], us, ut

def prf(sel, gold):
    c = len(sel & gold); p = c / max(1, len(sel)); r = c / max(1, len(gold))
    return 100 * p, 100 * r, (200 * p * r / (p + r) if p + r else 0.0)

def run(name, d):
    m = AutoModel.from_pretrained(d, add_pooling_layer=False).cuda().eval()
    res = {"dir": d, "tatoeba": {k: {} for k in POOL}, "bucc": {k: {} for k in POOL}}
    for l in T36:
        ds = load_dataset("google/xtreme", f"tatoeba.{l}", split="validation")
        src, tgt = embed(m, ds["source_sentence"]), embed(m, ds["target_sentence"])
        for k in POOL: res["tatoeba"][k][l] = 100.0 * float((np.argmax(src[k] @ tgt[k].T, 1) == np.arange(len(ds))).mean())
    for k in POOL: res["tatoeba"][k]["avg"] = float(np.mean([res["tatoeba"][k][l] for l in T36]))
    print(name, "tatoeba", {k: round(res["tatoeba"][k]["avg"], 2) for k in POOL}, flush=True)
    if "--skip_bucc" not in sys.argv:
        for l in ("de", "fr", "ru", "zh"):
            per = {}
            for sp in ("sample", "training"):
                si, st, ti, tt, gold = load_bucc(l, sp)
                us, ut = sorted(set(st)), sorted(set(tt))
                es, et = embed(m, us), embed(m, ut)
                per[sp] = {k: (mine(es[k], et[k]), gold) for k in POOL}
                per[sp]["_maps"] = (si, st, ti, tt)
            for k in POOL:
                # threshold on dev (sample): best-F1 cut over the sorted mined list (bucc_optimize)
                mined, gold = per["sample"][k]; pairs, _, _ = bucc_pairs(mined, *per["sample"]["_maps"])
                best, th, sel, c = (0.0, 0.0), None, set(), 0
                for i, (s, ps) in enumerate(pairs):
                    for p_ in ps:
                        if p_ in gold: c += 1
                        sel.add(p_)
                    P, R = c / len(sel), c / max(1, len(gold)); F = 2 * P * R / (P + R) if P + R else 0
                    if F > best[0]: best = (F, s); th = (s + pairs[i + 1][0]) / 2 if i + 1 < len(pairs) else s
                if th is None: th = float("inf")   # no dev pair is gold (collapsed encoder) -> mine nothing on test (F1 0)
                mined_t, gold_t = per["training"][k]; pairs_t, _, _ = bucc_pairs(mined_t, *per["training"]["_maps"])
                sel_t = {p_ for s, ps in pairs_t if s >= th for p_ in ps}
                P, R, F = prf(sel_t, gold_t)
                res["bucc"][k][l] = {"f1": F, "p": P, "r": R, "dev_f1": 100 * best[0], "threshold": th}
            print(name, "bucc", l, {k: round(res["bucc"][k][l]["f1"], 2) for k in POOL}, flush=True)
        for k in POOL: res["bucc"][k]["avg"] = float(np.mean([res["bucc"][k][l]["f1"] for l in ("de", "fr", "ru", "zh")]))
    os.makedirs(OUT, exist_ok=True); json.dump(res, open(f"{OUT}/{name}.retrieval.json", "w"), indent=1)
    print("RETR", name, json.dumps({k: {"tatoeba": round(res["tatoeba"][k]["avg"], 2), "bucc": round(res["bucc"][k].get("avg", float("nan")), 2)} for k in POOL}), flush=True)
    del m; torch.cuda.empty_cache()

for arg in sys.argv[1:]:
    if arg.startswith("--"): continue
    n, d = arg.split("=", 1); t0 = time.time(); run(n, d); print(n, f"{(time.time()-t0)/60:.1f} min", flush=True)
