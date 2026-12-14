"""Held-out probe rows for tests B and C (rows the pretraining never saw), in the pretraining row format (zh = visible side, x = masked side,
x_spans = the targeted mask, x_units = word units for the random twin).
  ty: TyDiQA-GoldP DEV (8 non-English languages): zh = question, x = the passage sentence holding the answer; x_spans = "crand" =
      k random content words of x (content = not in the language's top-100 words of the training rows, >= 2 chars), k = number of x words
      that also occur in the question (the qovC recipe; skipped if k = 0). Also stores qov_spans (the question-overlap words) and qov_partner[i] = that word's first position in the question.
  mq: XNLI cognate rows (sinoxenic pairs_vi_de: zh-vi + en-de, the same cognate recipe on another corpus) - never in the MLQA rows.
      4,000 rows, seed 42; x_spans = cognates (incl. the held-out-type ones folded in, as dense_cogpairs does), zh_spans[i] = partner of x_spans[i].
Output: why/data/{ty_dev_rows,mq_xnli_rows}.jsonl"""
import json, re, random, collections, os
os.environ.setdefault("HF_HOME", "/tmp/tudao/hf_home"); os.environ["HF_DATASETS_OFFLINE"] = "1"
from datasets import load_dataset
from why_common import W, P
rng = random.Random(42)
LC = dict(arabic="ar", bengali="bn", finnish="fi", indonesian="id", korean="ko", russian="ru", swahili="sw", telugu="te")
WR = re.compile(r"[^\s\[\](){}.,:;!?\"'«»“”‘’،؟।–—/]+")
def low(w): return "".join(c for c in w.lower() if c not in P)
# top-100 words per language from the TyDiQA training rows (the qovC source)
freq = collections.defaultdict(collections.Counter)
for l in open("/tmp/tudao/jcls_tasks/task_cog/tydiqa_qovC/xtreme_cog.jsonl"):
    r = json.loads(l); freq[r["lang"]].update(low(m.group()) for m in WR.finditer(r["x"]))
TOP = {k: {w for w, _ in c.most_common(100)} for k, c in freq.items()}
SENT = re.compile(r"(?<=[.!?।])\s+")
out, skip = [], 0
for r in load_dataset("google/xtreme", "tydiqa", split="validation"):
    lg = LC.get(r["id"].split("-")[0])
    if lg is None: continue
    c, a0 = r["context"], r["answers"]["answer_start"][0]; pos = 0; sent = None
    for s in SENT.split(c):
        st = c.find(s, pos); pos = st + len(s)
        if st <= a0 < pos: sent = s; break
    if not sent: skip += 1; continue
    q = {low(m.group()) for m in WR.finditer(r["question"])} - {""}
    ws = [(m.start(), m.end(), low(m.group())) for m in WR.finditer(sent)]
    qov = [[s, e] for s, e, w in ws if w in q]; k = len(qov)
    qpos = {}   # first occurrence of each question word in the question = the visible partner of a question-overlap word
    for m in WR.finditer(r["question"]): qpos.setdefault(low(m.group()), [m.start(), m.end()])
    qov_partner = [qpos[w] for s, e, w in ws if w in q]
    cont = [[s, e] for s, e, w in ws if len(w) >= 2 and w not in TOP.get(lg, set())]
    if k == 0 or not cont: skip += 1; continue
    spans = sorted(rng.sample(cont, min(k, len(cont))))
    out.append(dict(lang=lg, id=r["id"], zh=r["question"], x=sent, x_spans=spans, qov_spans=qov, qov_partner=qov_partner, held_x_spans=[],
                    x_units=[[s, e, i] for i, (s, e, _) in enumerate(ws)]))
with open(f"{W}/data/ty_dev_rows.jsonl", "w") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("ty rows", len(out), "skipped", skip, collections.Counter(r["lang"] for r in out))
rows = [json.loads(l) for l in open("/tmp/tudao/sinoxenic/data/pairs_vi_de.jsonl")]
rng.shuffle(rows); mq = []
for r in rows:
    pr = sorted(zip(r["x_spans"] + r.get("held_x_spans", []), r["zh_spans"] + r.get("held_zh_spans", [])))   # keep x <-> zh partner pairing
    r["x_spans"], r["zh_spans"] = [x for x, _ in pr], [z for _, z in pr]; r["held_x_spans"], r["held_zh_spans"] = [], []
    if r["x_spans"]: mq.append(r)
    if len(mq) == 4000: break
with open(f"{W}/data/mq_xnli_rows.jsonl", "w") as f:
    for r in mq: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("mq rows", len(mq), collections.Counter(r["lang"] for r in mq))
