"""Phase 3 pretraining: the frozen exp001/train.py with a chosen pretraining seed. Changes are small asserted in-memory patches; no frozen file is edited.
  --variant mcm       exp001 mcm arm (unchanged objective) + read-only monitoring over the whole run + snapshots
  --variant mlm       exp001 mlm arm (content-word mask, fixed per row)
  --variant mlm15dyn  standard 15% MLM, mask redrawn every epoch (as EXP002-B)
  --variant mcm_rand  control: teacher sees random whole words masked, same token count per row as the content mask, never the content-mask words
  --variant mcm_nomask control: teacher sees the clean row
  --pretrain-seed N   data order, dropout, MLM corruption, random masks and the new predictor's initial weights
Other arguments go to exp001/train.py."""
import json, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]; F = REPO / "exp001/train.py"; src = F.read_text()
def pop(k): i = sys.argv.index(k); v = sys.argv[i + 1]; del sys.argv[i:i + 2]; return v
v, seed = pop("--variant"), int(pop("--pretrain-seed")); g = {"__name__": "__main__", "__file__": str(F)}; ARM = dict(mcm="mcm", mcm_rand="mcm", mcm_nomask="mcm", mlm="mlm", mlm15dyn="mlm15")[v]; sys.argv += ["--arm", ARM]
def sub(a, b):
    global src
    assert src.count(a) == 1, f"patch target found {src.count(a)} times: {a}"; src = src.replace(a, b)
sub('C = json.load(open(REPO / "exp001/config.json"));', f'C = json.load(open(REPO / "exp001/config.json")); C["pretrain"]["seed"] = {seed}; C["phase3_variant"] = {v!r};')
sub("P, A, epochs, a.max_rows,", f"P, A, {v!r}, epochs, a.max_rows,")                              # separate checkpoint key per variant
if v == "mlm15dyn": sub("np.random.default_rng([seed, i])", 'np.random.default_rng([seed, i, S["ep"]])')
CONTENT = 'if A["mask"] == "cogx": sel = overlap_tokens(enc["offset_mapping"], enc.sequence_ids(), r["x_spans"])'
def random_words(r, offs, sids, k, rng):
    """k tokens made of whole words outside the content mask, in random order; a word that would overshoot k is skipped."""
    hit = [(s, e) for s, e in r["x_spans"]]; W = [(s, e) for s, e, _ in r["x_units"] if not any(s < b and e > a for a, b in hit)]; tk = []
    for s, e in W: tk.append([t for t, ((x, y), q) in enumerate(zip(offs, sids)) if q == 1 and y > x and x < e and y > s])
    out = set()
    for j in rng.permutation(len(W)):
        n = set(tk[j]) - out
        if n and len(out) + len(n) <= k: out |= n
        if len(out) == k: break
    return out
if v == "mcm_rand": sub(CONTENT, CONTENT + '; sel = random_words(r, enc["offset_mapping"], enc.sequence_ids(), len(sel), np.random.default_rng([seed, i, 7])) - sel'); g["random_words"] = random_words
if v == "mcm_nomask": sub(CONTENT, 'if A["mask"] == "cogx": sel = set()')
if ARM == "mcm":
    sys.path[:0] = [str(REPO / "experiment/master_xlm/sinoxenic/src"), str(REPO / "exp002"), str(REPO / "exp003")]; import monitor; g["probe"] = monitor
    sub("return ids, [int(t in sel) for t in range(len(ids))]", "return ids, [int(t in sel) for t in range(len(ids))], i")
    sub("max(len(x) for x, _ in b)", "max(len(x) for x, _, _ in b)"); sub("for j, (x, m) in enumerate(b)", "for j, (x, m, _) in enumerate(b)")
    sub("    return ids, att, msk\n", "    return ids, att, msk, [q for _, _, q in b]\n"); sub("for ids, att, msk in it:", "for ids, att, msk, idx in it:")
    sub('while S["ep"] < epochs and S["step"] < end and not stop:', 'probe.start(model, rows, DS(), collate, out, tok)\nwhile S["ep"] < epochs and S["step"] < end and not stop:')
    sub("if jepa: loss, _, _ = model(", "if jepa: loss, pr_, tg_ = model(")
    sub("loss.backward(); gn =", "probe.before(S['step'] + 1, pr_, tg_); loss.backward(); probe.grads(); gn =")
    sub("if jepa: model.update_target()", "if jepa: model.update_target()\n            probe.after(S['step'] + 1, float(loss), float(gn), sch.get_last_lr(), idx, ids, att, msk)")
exec(compile(src, str(F), "exec"), g)
