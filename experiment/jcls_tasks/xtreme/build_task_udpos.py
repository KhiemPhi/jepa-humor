"""UD-POS H90 (2026-12-02) pretrain rows. Source: the OPUS-100 X>en rows of xtreme_x2en (zh = X sentence, visible; x = English sentence, masked).
Task languages only: the 32 UD-POS languages that have OPUS rows (tl has none); bn/ka/ml/ms/my dropped. Balanced: up to 6,000 rows per language.
Every mask masks the same k = max(1, round(0.15 * n_words)) English words per row (so randx on the crand rows is word-count matched):
  udC: k random content words (not in the 100 most frequent English words of these rows, length >= 2)
  udF: k random function words (the 100 most frequent; fewer if the row has fewer)
  udA: k random translation-aligned content words (original x2en x_spans, i.e. recoverable from the X side)
Output: /tmp/tudao/jcls_tasks/task_cog/udpos_{C,F,A}/xtreme_cog.jsonl"""
import collections, json, os, random
SRC = "/tmp/tudao/jcls_tasks/xtreme_x2en/xtreme_cog.jsonl"
UD = set("af ar bg de el en es et eu fa fi fr he hi hu id it ja kk ko mr nl pt ru ta te th tl tr ur vi yo zh".split())
CAP = 6000
rng = random.Random(42)
by = collections.defaultdict(list)
for l in open(SRC):
    r = json.loads(l); src = r["dir"].split(">")[0]
    if src in UD: by[src].append(r)
rows = []
for k in sorted(by):
    rows += rng.sample(by[k], min(CAP, len(by[k])))
rng.shuffle(rows)
print("langs", len(by), {k: min(CAP, len(v)) for k, v in sorted(by.items())}, "rows", len(rows))
w = lambda r, u: r["x"][u[0]:u[1]].lower()
freq = collections.Counter(w(r, u) for r in rows for u in r["x_units"])
FUNC = {x for x, _ in freq.most_common(100)}
out = {m: [] for m in "CFADNM"}
rngN = random.Random(42)   # H99: seed 42 (user: all seed 42); own generator so the C/F/A draws stay byte-identical
for r in rows:
    units = [u for u in r["x_units"] if len(w(r, u)) >= 2]
    k = max(1, round(0.15 * len(r["x_units"])))
    cont = [u for u in units if w(r, u) not in FUNC]
    func = [u for u in r["x_units"] if w(r, u) in FUNC]
    alnset = {tuple(s) for s in r["x_spans"]}
    aln = [u for u in cont if (u[0], u[1]) in alnset]
    for m, pool in (("C", cont), ("F", func), ("A", aln)):
        pick = sorted(rng.sample(pool, min(k, len(pool))))
        if pick:
            o = dict(r); o["x_spans"] = [[u[0], u[1]] for u in pick]; o["zh_spans"] = []; o["lang"] = r["dir"].split(">")[0]; out[m].append(o)
    nonal = [u for u in units if (u[0], u[1]) not in alnset]   # H99 udN: k random NON-aligned words (not recoverable from X; under --xview the target keeps only X-predictable content)
    if nonal:
        pick = sorted(rngN.sample(nonal, min(k, len(nonal))))
        o = dict(r); o["x_spans"] = [[u[0], u[1]] for u in pick]; o["zh_spans"] = []; o["lang"] = r["dir"].split(">")[0]; out["N"].append(o)
    if nonal and len(nonal) < len(units):   # H106 udM: ALL non-aligned words (no sampling -> other draws unchanged); target keeps only X-supplied words
        o = dict(r); o["x_spans"] = [[u[0], u[1]] for u in nonal]; o["zh_spans"] = []; o["lang"] = r["dir"].split(">")[0]; out["M"].append(o)
    if aln:   # H91 udD: ALL aligned content words (no sampling -> C/F/A draws unchanged)
        o = dict(r); o["x_spans"] = [[u[0], u[1]] for u in aln]; o["zh_spans"] = []; o["lang"] = r["dir"].split(">")[0]; out["D"].append(o)
for m, R in out.items():
    d = f"/tmp/tudao/jcls_tasks/task_cog/udpos_{m}"; os.makedirs(d, exist_ok=True)
    with open(f"{d}/xtreme_cog.jsonl", "w") as f:
        for o in R: f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(m, len(R), "words/row", round(sum(len(o["x_spans"]) for o in R) / len(R), 2))
print("func sample", sorted(FUNC)[:40])
