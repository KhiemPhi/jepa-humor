"""RECONSTRUCTION (2026-12-17) of the TyDiQA "crand" rows task_cog/tydiqa_qovC. The original H77 builder (2026-12-02) ran inline and was not saved.
Rule (TYDIQA_BEST.md, tsne/build_ty_cdens.py): same rows as tydiqa_qovS; per row, x_spans <- k random CONTENT words of the passage sentence,
k = the row's question-overlap count (len of the qovS x_spans); content = not among the language's 100 most frequent words, length >= 2.
random.Random(42). Original logged masked_frac (xt_qa_tyC4m8_te pretrain.json) = 0.073 of tokens; compare with the printed value."""
import collections, json, os, random
SRC = "/tmp/tudao/jcls_tasks/task_cog/tydiqa_qovS/xtreme_cog.jsonl"; OUT = "/tmp/tudao/jcls_tasks/task_cog/tydiqa_qovC"
R = [json.loads(x) for x in open(SRC)]; rng = random.Random(42)
freq = collections.defaultdict(collections.Counter)
for r in R:
    for s, e, _ in r["x_units"]: freq[r["lang"]][r["x"][s:e].lower()] += 1
stop = {l: {w for w, _ in c.most_common(100)} for l, c in freq.items()}
os.makedirs(OUT, exist_ok=True); m = n = 0
with open(f"{OUT}/xtreme_cog.jsonl", "w") as fo:
    for r in R:
        cand = [[s, e] for s, e, _ in r["x_units"] if r["x"][s:e].lower() not in stop[r["lang"]] and len(r["x"][s:e]) >= 2]
        k = len(r["x_spans"]); r["x_spans"] = sorted(rng.sample(cand, min(k, len(cand))))
        m += len(r["x_spans"]); n += len(r["x_units"]); fo.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"rows {len(R)} (original 68,320), masked word fraction {m / n:.3f}")
