"""2026-11-30 H44 (inside the user's cognate-pair MLQA run): denser cognate signal per row.
From task_cog/mlqa_pairs: the 20% held-out cognates become maskable cognates too (XTREME never evaluates held-out types),
and only rows with >= MIN cognates are kept. Everything else (pairs, directions, text) unchanged.
Usage: python dense_cogpairs.py <in xtreme_cog.jsonl> <out dir> [MIN=2]"""
import collections, json, os, sys
src, out = sys.argv[1], sys.argv[2]; MIN = int(sys.argv[3]) if len(sys.argv) > 3 else 2
os.makedirs(out, exist_ok=True); c, n = collections.Counter(), collections.Counter()
with open(f"{out}/xtreme_cog.jsonl", "w") as f:
    for line in open(src, encoding="utf-8"):
        r = json.loads(line)
        pr = sorted(zip(r["x_spans"] + r["held_x_spans"], r["zh_spans"] + r["held_zh_spans"]))   # keep zh_spans[i] <-> x_spans[i] paired
        r["x_spans"], r["zh_spans"] = [x for x, _ in pr], [z for _, z in pr]; r["held_x_spans"], r["held_zh_spans"] = [], []
        if len(r["x_spans"]) < MIN: continue
        f.write(json.dumps(r, ensure_ascii=False) + "\n"); c[r["dir"]] += 1; n[r["dir"]] += len(r["x_spans"])
st = {"source": src, "min_cognates": MIN, "held_merged": True, "by_dir": dict(sorted(c.items())),
      "cog_per_row": round(sum(n.values()) / max(1, sum(c.values())), 2), "_rows": sum(c.values())}
json.dump(st, open(f"{out}/stats.json", "w"), indent=1); print(json.dumps(st))
