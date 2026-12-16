"""Mask quantity and eligible rows per mask arm, on the rebuilt rows, with the repo's own span functions (why_common.py = copies of pretrain_x.py).
Usage: python audit/mask_quantity_audit.py  -> reports/mask_quantity.json. CPU only, no training."""
import json, os, sys
from pathlib import Path
import numpy as np
os.environ.setdefault("HF_HOME", str(Path.home() / "research/cache/huggingface"))
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / "experiment/jcls_tasks/xtreme/why"))
from why_common import overlap_tokens, random_matched_spans
from transformers import AutoTokenizer
REB = Path(os.environ.get("JEPA_DATA", Path.home() / "research/datasets/jepa-humor")) / "rebuilt"; tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base"); N = 40000; out = {}
def rng(i): return np.random.default_rng([42, i])                       # pretrain_x.py: static per-row rng
def keep(sp, g, p): return sp if p >= 1 else [s for s in sp if g.random() < p]
for name, f, p in (("tydiqa_qovC keep=1.0", "task_cog/tydiqa_qovC/xtreme_cog.jsonl", 1), ("tydiqa_qovC keep=0.8 (inferred m8)", "task_cog/tydiqa_qovC/xtreme_cog.jsonl", .8),
                   ("xnli pairs vi+de", "sinoxenic/pairs_vi_de.jsonl", 1), ("xnli pairs fr", "sinoxenic/pairs_fr.jsonl", 1), ("mlqa SUBSTITUTE", "task_cog/mlqa_pairs_dense_1way.SUBSTITUTE/xtreme_cog.jsonl", 1)):
    rows = [json.loads(l) for l in open(REB / f)][:N]; m = {k: [] for k in ("target", "randx", "rand15", "xside15")}; L = []; trunc = lost = 0
    for i, r in enumerate(rows):
        e = tok(r["zh"], r["x"], truncation=True, max_length=128, return_offsets_mapping=True); o, s = e["offset_mapping"], e.sequence_ids(); L.append(len(o)); trunc += len(o) == 128
        g = rng(i); m["target"].append(len(overlap_tokens(o, s, keep(r["x_spans"], g, p), 1)))
        g = rng(i); rs = random_matched_spans(r, g); lost += len(r["x_spans"]) - len(rs); m["randx"].append(len(overlap_tokens(o, s, keep(rs, g, p), 1)))
        n = sum(x is not None for x in s); m["rand15"].append(max(1, round(.15 * n))); m["xside15"].append(max(1, round(.15 * s.count(1))))
    T = sum(L); a, b = np.array(m["target"]), np.array(m["randx"])
    out[name] = dict(rows=len(rows), mean_tokens=round(T / len(rows), 1), at_128_tokens_pct=round(100 * trunc / len(rows), 2), masked_per_token={k: round(sum(v) / T, 4) for k, v in m.items()},
                     rows_with_zero_masked_pct={k: round(100 * float(np.mean(np.array(v) == 0)), 2) for k, v in m.items()}, target_over_randx_tokens=round(a.sum() / b.sum(), 3),
                     rows_with_equal_count_pct=round(100 * float((a == b).mean()), 1), random_spans_dropped_pct=round(100 * lost / sum(len(r["x_spans"]) for r in rows), 2))
    print(name, json.dumps(out[name]), flush=True)
(REPO / "reports").mkdir(exist_ok=True); (REPO / "reports/mask_quantity.json").write_text(json.dumps(out, indent=1))
