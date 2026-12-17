"""2026-11-30 H49 (user: does doing both directions hurt vs one way?): one-way copy of mlqa_pairs_dense.
Keeps en>de and en>es only (English = visible side A, de/es = masked side), drops de>en / es>en; de<>es and zh<>vi keep both directions.
Usage: python oneway_cogpairs.py <in xtreme_cog.jsonl> <out dir> [extra dirs to drop, comma-separated]
14:45 (H50, user: one way for the other languages too): optional 3rd arg drops more directions, e.g. es>de,zh>vi."""
import collections, json, os, sys
src, out = sys.argv[1], sys.argv[2]; DROP = {"de>en", "es>en"} | (set(sys.argv[3].split(",")) if len(sys.argv) > 3 else set()); c = collections.Counter(); os.makedirs(out, exist_ok=True)
with open(f"{out}/xtreme_cog.jsonl", "w") as f:
    for line in open(src, encoding="utf-8"):
        r = json.loads(line)
        if r["dir"] in DROP: continue
        f.write(line if line.endswith("\n") else line + "\n"); c[r["dir"]] += 1
st = {"source": src, "dropped_dirs": sorted(DROP), "by_dir": dict(sorted(c.items())), "_rows": sum(c.values())}
json.dump(st, open(f"{out}/stats.json", "w"), indent=1); print(json.dumps(st))
