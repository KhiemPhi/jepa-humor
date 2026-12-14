"""TEST E, TyDiQA (WHY_EXPERIMENTS.md): test-time deletion on a fine-tuned QA model. Copy of tsne/ty_anchor_ablate.py (the MLM test that
passed) with an output dir and one extra condition for the MCM content-word mask. TyDiQA-GoldP dev, 8 non-English languages:
  intact      : unchanged
  anchors_del : delete every passage word that is also a question word (outside the gold answer)       = the MLM question-overlap skill
  control_del : delete the same number of random passage words that are NOT question words              = control
  content_del : delete the same number of passage CONTENT words that are not question words (>= 2 chars, not in the language's
                top-100 words of the training rows) = the kind of word the MCM crand mask hid in pretraining
Per-question F1 -> why/res/ty_abl/<arm>_s<seed>.json {cond: {id: F1}}.  Usage: python why_ty_ablate.py <ft_model_dir> <arm> <seed>"""
import sys, os, re, json, string, collections, numpy as np, torch
sys.path.insert(0, "/home/tudao/jepa-humor/experiment/master_xlm/sinoxenic/src")
from jepa_humor.finetune_xlm import _prepare_val_features, _postprocess, _run_inference
from datasets import load_dataset, Dataset; from transformers import AutoTokenizer, AutoModelForQuestionAnswering
W = os.path.dirname(os.path.abspath(__file__)); OUT = f"{W}/res/ty_abl"; os.makedirs(OUT, exist_ok=True)
P = set(string.punctuation) | set("«»“”‘’،؟।–—"); WR = re.compile(r"[^\s\[\](){}.,:;!?\"'«»“”‘’،؟।–—/]+")
LC = dict(arabic="ar", bengali="bn", finnish="fi", indonesian="id", korean="ko", russian="ru", swahili="sw", telugu="te")
def low(w): return "".join(ch for ch in w.lower() if ch not in P)
def norm(s): return "".join(c for c in s.lower() if c not in P).split()
def f1(p, g):
    p, g = norm(p), norm(g); c = sum((collections.Counter(p) & collections.Counter(g)).values())
    if not p or not g: return float(p == g)
    if c == 0: return 0.0
    pr, rc = c / len(p), c / len(g); return 2 * pr * rc / (pr + rc)
freq = collections.defaultdict(collections.Counter)
for l in open("/tmp/tudao/jcls_tasks/task_cog/tydiqa_qovC/xtreme_cog.jsonl"):
    r = json.loads(l); freq[r["lang"]].update(low(m.group()) for m in WR.finditer(r["x"]))
TOP = {k: {w for w, _ in c.most_common(100)} for k, c in freq.items()}
def variant(r, cond, rng):
    c = r["context"]; at = r["answers"]["text"][0]; q = set(norm(r["question"])); top = TOP.get(LC[r["id"].split("-")[0]], set())
    occ = [m.start() for m in re.finditer(re.escape(at), c)]
    if not occ: return c, r["answers"]["answer_start"][0]
    a0 = min(occ, key=lambda p: abs(p - r["answers"]["answer_start"][0])); a1 = a0 + len(at)
    ws = [(m.start(), m.end(), low(m.group())) for m in WR.finditer(c)]
    out_ans = [i for i, (s, e, w) in enumerate(ws) if w and (e <= a0 or s >= a1)]
    anc = [i for i in out_ans if ws[i][2] in q]
    if cond == "intact" or not anc: return c, a0
    if cond == "anchors_del": pick = anc
    else:
        pool = [i for i in out_ans if ws[i][2] not in q and (cond != "content_del" or (len(ws[i][2]) >= 2 and ws[i][2] not in top))]
        pick = list(rng.choice(pool, min(len(anc), len(pool)), replace=False)) if pool else []
    pick = sorted(pick); new, pos, na0 = [], 0, a0
    for i in pick:
        s, e, _ = ws[i]; new.append(c[pos:s]); pos = e + (1 if c[e:e + 1] == " " else 0)
        if e <= a0: na0 -= pos - s
    new.append(c[pos:]); nc = "".join(new); assert nc[na0:na0 + len(at)] == at
    return nc, na0
if __name__ == "__main__":
    model_dir, arm, seed = sys.argv[1:4]
    COND = ["intact", "anchors_del", "control_del", "content_del"]
    tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base"); dev = "cuda"
    model = AutoModelForQuestionAnswering.from_pretrained(model_dir).to(dev).eval()
    dv = [r for r in load_dataset("google/xtreme", "tydiqa", split="validation") if not r["id"].startswith("english")]
    out = {}
    for cond in COND:
        rng = np.random.RandomState(42); rows = []
        for r in dv:
            c, a0 = variant(r, cond, rng); rows.append(dict(id=r["id"], question=r["question"], context=c, answers=dict(text=r["answers"]["text"][:1], answer_start=[a0])))
        ex = Dataset.from_list(rows)
        fe = ex.map(lambda x: _prepare_val_features(x, tok, 384, 128), batched=True, remove_columns=ex.column_names); fd = fe.to_dict()
        s, e = _run_inference(model, fd, dev, 128, True); preds = _postprocess(ex.to_dict(), fd, s, e)
        out[cond] = {r["id"]: 100 * max(f1(preds.get(r["id"], ""), g) for g in r["answers"]["text"]) for r in dv}
        print(arm, seed, cond, round(float(np.mean(list(out[cond].values()))), 2), flush=True)
    json.dump(out, open(f"{OUT}/{arm}_s{seed}.json", "w"))
