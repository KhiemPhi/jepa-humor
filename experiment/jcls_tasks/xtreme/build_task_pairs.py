"""H41 (2026-11-29) pair rows for pretrain_x.py --pair_rows 1: the task's own sentence PAIRS from XTREME translate-train (train files only).
Each row = one translated training pair: zh = X premise / sentence1, zh2 = X hypothesis / sentence2, x / x2 = the English pair (labels unused).
Same sources, English detokenisation, length filter (each English side 25-300 chars... hypotheses are short, so >= 5) and evalhash dedup as
build_task_x2en.py. Usage: python build_task_pairs.py xnli|pawsx ; env PAIR_CAP = pairs per language.
Output: /tmp/tudao/jcls_tasks/task_pairs/<task>/{pairs.jsonl, stats.json}."""
import glob, json, os, random, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalhash
def detok(s):   # copied from build_task_x2en.py (importing it would load the aligner)
    s = re.sub(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", s.replace(" n 't", "n't").replace(" 't", "'t"))
    return re.sub(r" ([,.;:!?%)])", r"\1", re.sub(r"([(\$]) ", r"\1", s)).strip()
TASK = sys.argv[1]; CAP = int(os.environ.get("PAIR_CAP", 13000))
RAW = "/tmp/tudao/xtreme_raw/translate_train"; OUT = os.environ.get("PAIR_OUT", f"/tmp/tudao/jcls_tasks/task_pairs/{TASK}"); os.makedirs(OUT, exist_ok=True)   # PAIR_OUT gated 2026-12-06 (H185); unset = unchanged
SUB = {"xnli": "XNLI", "pawsx": "PAWSX"}[TASK]
EVAL = evalhash.build(); rng = random.Random(42); rows, stats = [], {}
for f in sorted(glob.glob(f"{RAW}/{SUB}/translate-train/en-*-translated.tsv")):
    l = f.split("/")[-1].split("-")[1]; cand, seen, n_eval = [], set(), 0
    for line in open(f, encoding="utf-8"):
        c = line.rstrip("\n").split("\t")
        if len(c) < 4: continue
        ep, eh, xp, xh = detok(c[0]), detok(c[1]), c[2].strip(), c[3].strip()
        if not (5 <= len(ep) <= 300 and 5 <= len(eh) <= 300 and xp and xh and len(xp) <= 300 and len(xh) <= 300) or (ep, eh) in seen: continue
        if any(evalhash.h(s) in EVAL for s in (ep, eh, xp, xh)): n_eval += 1; continue
        seen.add((ep, eh)); cand.append((xp, xh, ep, eh))
    rng.shuffle(cand); kept = cand[:CAP]
    rows += [{"lang": "en", "zh": xp, "zh2": xh, "x": ep, "x2": eh, "zh_spans": [], "x_spans": [], "x_units": [], "pair": f"{l}-en", "dir": f"{l}>en"}
             for xp, xh, ep, eh in kept]
    stats[l] = {"candidates": len(cand), "eval_dropped": n_eval, "rows": len(kept)}; print(l, stats[l], flush=True)
rng.shuffle(rows)
with open(f"{OUT}/pairs.jsonl", "w") as fo:
    for r in rows: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
stats["_rows"] = len(rows); json.dump(stats, open(f"{OUT}/stats.json", "w"), indent=1); print("BUILD DONE", len(rows), flush=True)
