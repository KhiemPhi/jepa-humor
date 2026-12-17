"""x2en data for XTREME (2026-11-28, user: "trying changing the masking strategy too").
Why: Tatoeba is X->English. The cognate data pairs languages with EACH OTHER (es-pt, hi-ur, ...); only en-de/en-fr/en-yo touch English,
and per-language Tatoeba of the multi-pair JEPA shows it wins only on the English pair (deu mean_L12 57.5 vs MLM 27.8) and loses where
English was never the partner (spa/vie/cmn). The XNLI x2en JEPA (X context, mask the English words inferable from X) reached Tatoeba-36
mean_L7 76.6 vs MLM 67.3. Same idea on OPUS-100: pair = (X sentence visible, English sentence), masked = English words aligned to X by
mutual nearest neighbour of frozen XLM-R layer-8 token states (as build_x2en_align.py; token level, so zh/ja/th/my need no segmenter).
Row format = build_cog_xtreme.py (zh = visible side, x = masked side, x_spans = masked English words) -> pretrain_x.py --mask cogx.
Eval sentences (evalhash) are excluded. Output: $X2EN_OUT/{xtreme_cog.jsonl, stats.json}."""
import os, json, random, collections, unicodedata, torch, torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel
import evalhash
OUT = os.environ.get("X2EN_OUT", "/tmp/tudao/jcls_tasks/xtreme_x2en"); os.makedirs(OUT, exist_ok=True)
CAP = int(os.environ.get("X2EN_CAP", 20000))
LANGS = os.environ.get("X2EN_LANGS", "af ar bg bn de el es et eu fa fi fr he hi hu id it ja ka kk ko ml mr ms my nl pt ru ta te th tr ur vi yo zh").split()
EVAL = evalhash.build(); rng = random.Random(42)
tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base"); SPECIAL = set(tok.all_special_ids)
M = AutoModel.from_pretrained("FacebookAI/xlm-roberta-base", add_pooling_layer=False).cuda().eval()
def words(s):
    out, st = [], None
    for k, c in enumerate(s + " "):
        if unicodedata.category(c)[0] in "LM": st = k if st is None else st
        elif st is not None: out.append((st, k, s[st:k])); st = None
    return out
@torch.no_grad()
def enc(sents):
    b = tok(sents, truncation=True, max_length=128, padding=True, return_offsets_mapping=True, return_tensors="pt")
    off = b.pop("offset_mapping").tolist()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = M(**{k: v.cuda() for k, v in b.items()}, output_hidden_states=True).hidden_states[8].float()
    ids, am = b["input_ids"].tolist(), b["attention_mask"].tolist()
    keep = [[t for t in range(len(ids[j])) if am[j][t] and ids[j][t] not in SPECIAL] for j in range(len(sents))]
    return F.normalize(h, dim=-1), keep, off
rows, stats = [], {}
for l in LANGS:
    try: ds = load_dataset("Helsinki-NLP/opus-100", f"{l}-en" if l < "en" else f"en-{l}", split="train")
    except Exception as e: print("skip", l, e, flush=True); continue
    seen, cand = set(), []
    for t in ds["translation"]:
        e, x = t["en"].strip(), t[l].strip()
        if 25 <= len(e) <= 300 and 1 <= len(x) <= 300 and e not in seen: seen.add(e); cand.append((x, e))
    rng.shuffle(cand); kept, n_eval, n_w, n_m = [], 0, 0, 0
    for i in range(0, len(cand), 256):
        if len(kept) >= CAP: break
        chunk = cand[i:i + 256]; ch = [(x, e) for x, e in chunk if evalhash.h(x) not in EVAL and evalhash.h(e) not in EVAL]; n_eval += len(chunk) - len(ch)
        if not ch: continue
        hx, kx, _ = enc([x for x, _ in ch]); he, ke, oe = enc([e for _, e in ch])
        for j, (x, e) in enumerate(ch):
            X, E = kx[j], ke[j]
            if not X or not E: continue
            S = he[j, E] @ hx[j, X].T; a, b = S.argmax(1).tolist(), S.argmax(0).tolist()
            al = [E[k] for k in range(len(E)) if b[a[k]] == k]
            W = words(e); sp = [[ws, we] for ws, we, _ in W if any(oe[j][t][0] < we and oe[j][t][1] > ws for t in al)]
            n_w += len(W); n_m += len(sp)
            if not sp or len(kept) >= CAP: continue
            kept.append({"lang": "en", "zh": x, "x": e, "zh_spans": [], "x_spans": sp, "x_units": [[s_, e_, k] for k, (s_, e_, _) in enumerate(W)],
                         "pair": f"{l}-en", "dir": f"{l}>en"})
    rows += kept
    stats[l] = {"candidates": len(cand), "eval_dropped": n_eval, "rows": len(kept), "masked_word_frac": round(n_m / max(1, n_w), 3)}
    print(l, json.dumps(stats[l]), flush=True)
rng.shuffle(rows)
with open(f"{OUT}/xtreme_cog.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
stats["_rows"] = len(rows); json.dump(stats, open(f"{OUT}/stats.json", "w"), indent=1, ensure_ascii=False)
print("BUILD DONE", len(rows), flush=True)
