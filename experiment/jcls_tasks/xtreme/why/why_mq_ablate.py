"""TEST E, MLQA (WHY_EXPERIMENTS.md): test-time deletion on a fine-tuned (SQuAD-en, ft_mlqa.py G-XLT recipe) QA model, on the 8 MLQA test
cells whose question and context languages are a cognate pair the MCM mask trained on (context-question: vi-zh, zh-vi, de-en, en-de,
es-en, en-es, es-de, de-es). Conditions per question:
  intact     : unchanged
  cog_del    : delete every context cognate of a question word (mq_coglex.anchors; outside the gold answer)
  control_del: delete the same number of random context spans with the same character lengths, not cognates, outside the answer
Per-question F1 (MLQA-style: zh scored per character, others per whitespace token, punctuation stripped) -> why/res/mq_abl/<arm>_s<seed>.json
{cell: {cond: {id: F1}, "_anchored": [ids with >= 1 cognate deleted]}}.  Usage: python why_mq_ablate.py <ft_model_dir> <arm> <seed>"""
import sys, os, json, re, string, collections, numpy as np, torch
sys.path.insert(0, "/home/tudao/jepa-humor/experiment/master_xlm/sinoxenic/src")
from jepa_humor.finetune_xlm import _prepare_val_features, _postprocess, _run_inference
from datasets import Dataset; from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from mq_coglex import anchors, COG_CELLS
W = os.path.dirname(os.path.abspath(__file__)); OUT = f"{W}/res/mq_abl"; os.makedirs(OUT, exist_ok=True)
MLQA = "/tmp/tudao/sinoxenic/raw/MLQA_V1/test"; P = set(string.punctuation) | set("«»“”‘’，。！？、；：（）《》")
def toks(s, lang):
    s = "".join(c for c in s.lower() if c not in P)
    return [c for c in s if not c.isspace()] if lang == "zh" else s.split()
def f1(p, g, lang):
    p, g = toks(p, lang), toks(g, lang); c = sum((collections.Counter(p) & collections.Counter(g)).values())
    if not p or not g: return float(p == g)
    if c == 0: return 0.0
    pr, rc = c / len(p), c / len(g); return 2 * pr * rc / (pr + rc)
WS = re.compile(r"[^\W\d_]+", re.UNICODE); HANRUN = re.compile(r"[㐀-䶿一-鿿豈-﫿]+")
def variant(ex, cl, ql, cond, rng):
    c = ex["context"]; at = ex["answers"]["text"][0]; a0 = ex["answers"]["answer_start"][0]; a1 = a0 + len(at)
    if c[a0:a1] != at: return c, a0
    anc = [sp for sp in anchors(ex["question"], ql, c, cl) if sp[1] <= a0 or sp[0] >= a1]
    if cond == "intact" or not anc: return c, a0
    if cond == "cog_del": pick = anc
    else:   # same number of spans, same char lengths, never on a cognate or the answer
        busy = set(range(a0, a1)) | {i for s, e in anc for i in range(s, e)}; pick = []
        for s0, e0 in anc:
            n = e0 - s0
            if cl == "zh": cand = [i for m in HANRUN.finditer(c) for i in range(m.start(), m.end() - n + 1)]
            else: cand = [m.start() for m in WS.finditer(c) if m.end() - m.start() == n]
            cand = [i for i in cand if not any(k in busy for k in range(i, i + n))]
            if not cand: continue
            i = int(rng.choice(cand)); pick.append([i, i + n]); busy.update(range(i, i + n))
    pick = sorted(pick); new, pos, na0 = [], 0, a0
    for s, e in pick:
        new.append(c[pos:s]); pos = e + (1 if c[e:e + 1] == " " else 0)
        if e <= a0: na0 -= pos - s
    new.append(c[pos:]); nc = "".join(new); assert nc[na0:na0 + len(at)] == at
    return nc, na0
def load(cl, ql):
    d = json.load(open(f"{MLQA}/test-context-{cl}-question-{ql}.json")); rows = []
    for art in d["data"]:
        for para in art["paragraphs"]:
            for qa in para["qas"]:
                rows.append(dict(id=qa["id"], context=para["context"], question=qa["question"],
                                 answers=dict(text=[x["text"] for x in qa["answers"]], answer_start=[x["answer_start"] for x in qa["answers"]])))
    return rows
if __name__ == "__main__":
    model_dir, arm, seed = sys.argv[1:4]; only_rob = len(sys.argv) > 4 and sys.argv[4] == "rob_only"   # rob_only: just the R condition (seed-42 redo)
    tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base"); dev = "cuda"
    model = AutoModelForQuestionAnswering.from_pretrained(model_dir).to(dev).eval(); out = {}
    def score(dv, cl, conds_fn):
        res = {}
        for cond, make in conds_fn:
            rows = [make(r) for r in dv]; ex = Dataset.from_list(rows)
            fe = ex.map(lambda x: _prepare_val_features(x, tok, 384, 128), batched=True, remove_columns=ex.column_names); fd = fe.to_dict()
            s, e = _run_inference(model, fd, dev, 128, True); preds = _postprocess(ex.to_dict(), fd, s, e)
            res[cond] = {r["id"]: 100 * max(f1(preds.get(r["id"], ""), g, cl) for g in r["answers"]["text"]) for r in dv}
            print(arm, seed, cl, cond, round(float(np.mean(list(res[cond].values()))), 2), flush=True)
        return res
    # 2026-12-14 17:20 EST added (diagnosis R, "robustness to words the model cannot read"): the 7 SAME-language cells, intact vs 15% of the
    # context's words (letters-only words; zh: single Han chars) outside the answer deleted at random (seed 42). Keys "R:<lang>".
    def drop(r, cl, p, rng):
        c = r["context"]; at = r["answers"]["text"][0]; a0 = r["answers"]["answer_start"][0]; a1 = a0 + len(at)
        if c[a0:a1] != at: return dict(id=r["id"], question=r["question"], context=c, answers=dict(text=[at], answer_start=[a0]))
        units = [(m.start(), m.end()) for m in (re.finditer(r"[㐀-䶿一-鿿豈-﫿]", c) if cl == "zh" else WS.finditer(c)) if m.end() <= a0 or m.start() >= a1]
        pick = sorted(rng.choice(len(units), int(round(p * len(units))), replace=False).tolist()) if units else []
        new, pos, na0 = [], 0, a0
        for k in pick:
            s, e = units[k]; new.append(c[pos:s]); pos = e + (1 if c[e:e + 1] == " " else 0)
            if e <= a0: na0 -= pos - s
        new.append(c[pos:]); nc = "".join(new); assert nc[na0:na0 + len(at)] == at
        return dict(id=r["id"], question=r["question"], context=nc, answers=dict(text=[at], answer_start=[na0]))
    for l in ["en", "ar", "de", "es", "hi", "vi", "zh"]:
        dv = load(l, l); rng = np.random.RandomState(42)
        out[f"R:{l}"] = score(dv, l, [("intact", lambda r: dict(id=r["id"], question=r["question"], context=r["context"],
                                                                 answers=dict(text=r["answers"]["text"][:1], answer_start=r["answers"]["answer_start"][:1]))),
                                      ("drop15", lambda r: drop(r, l, 0.15, rng))])
    if only_rob:
        json.dump(out, open(f"{OUT}/{arm}_s{seed}_rob.json", "w")); sys.exit(0)
    for cl, ql in COG_CELLS:
        dv = load(cl, ql); out[f"{cl}-{ql}"] = {}
        for cond in ("intact", "cog_del", "control_del"):
            rng = np.random.RandomState(42); rows = []; anch = []
            for r in dv:
                c, a0 = variant(r, cl, ql, cond, rng)
                if cond == "cog_del" and c != r["context"]: anch.append(r["id"])
                rows.append(dict(id=r["id"], question=r["question"], context=c, answers=dict(text=r["answers"]["text"][:1], answer_start=[a0])))
            ex = Dataset.from_list(rows)
            fe = ex.map(lambda x: _prepare_val_features(x, tok, 384, 128), batched=True, remove_columns=ex.column_names); fd = fe.to_dict()
            s, e = _run_inference(model, fd, dev, 128, True); preds = _postprocess(ex.to_dict(), fd, s, e)
            if cond == "cog_del": out[f"{cl}-{ql}"]["_anchored"] = anch   # questions with >= 1 deletable cognate (E is scored on these)
            out[f"{cl}-{ql}"][cond] = {r["id"]: 100 * max(f1(preds.get(r["id"], ""), g, cl) for g in r["answers"]["text"]) for r in dv}
            print(arm, seed, cl, ql, cond, round(float(np.mean(list(out[f"{cl}-{ql}"][cond].values()))), 2), flush=True)
    json.dump(out, open(f"{OUT}/{arm}_s{seed}.json", "w"))
