"""PAWS-X H114 masks on the task pair rows (task_pairs/pawsx/pairs.jsonl: X pair zh/zh2, English pair x/x2).
O = English words shared by x and x2 IN ORDER (difflib LCS blocks over lowercased, punctuation-stripped words), in both sentences
    -> the target keeps only what differs between the two sentences (the swapped / changed words = what decides PAWS).
R = uniform random words of the English pair, same count as O, random.Random(42) (twin).
Writes x_spans / x2_spans (char spans) to task_pairs/pawsx_O and pawsx_R. Pretraining reads text only (no labels)."""
import json, os, re, random, difflib
SRC = "/tmp/tudao/jcls_tasks/task_pairs/pawsx/pairs.jsonl"; OUT = "/tmp/tudao/jcls_tasks/task_pairs"
rng = random.Random(42)
FRAC = float(os.environ.get("O_FRAC", "1"))   # 2026-12-04 gated (H120): <1 = mask only this random fraction of the O words (seed 42; R matches the count); outputs pawsx_{O,R}{pct}; 1 = unchanged
SUF = "" if FRAC == 1 else str(int(round(FRAC * 100)))
def words(s):
    return [(m.start(), m.end(), re.sub(r"\W+", "", m.group().lower())) for m in re.finditer(r"\S+", s)]
fo = {k: open(f"{OUT}/pawsx_{k}{SUF}/pairs.jsonl", "w") for k in "OR" if not os.makedirs(f"{OUT}/pawsx_{k}{SUF}", exist_ok=True)}
n, fr = 0, []
for l in open(SRC):
    r = json.loads(l); w1, w2 = words(r["x"]), words(r["x2"])
    sm = difflib.SequenceMatcher(a=[w[2] for w in w1], b=[w[2] for w in w2], autojunk=False)
    o1, o2 = set(), set()
    for b in sm.get_matching_blocks():
        o1.update(range(b.a, b.a + b.size)); o2.update(range(b.b, b.b + b.size))
    allw = [(0, i) for i in range(len(w1))] + [(1, j) for j in range(len(w2))]
    O = [(0, i) for i in sorted(o1)] + [(1, j) for j in sorted(o2)]
    if FRAC < 1: O = sorted(rng.sample(O, int(round(FRAC * len(O)))))
    R = rng.sample(allw, len(O))
    for k, sel in (("O", O), ("R", R)):
        o = dict(r); o["x_spans"] = [[w1[i][0], w1[i][1]] for s, i in sel if s == 0]; o["x2_spans"] = [[w2[i][0], w2[i][1]] for s, i in sel if s == 1]
        fo[k].write(json.dumps(o, ensure_ascii=False) + "\n")
    n += 1; fr.append(len(O) / max(1, len(allw)))
print(n, "rows; O/R words masked frac mean", round(sum(fr) / len(fr), 3))
