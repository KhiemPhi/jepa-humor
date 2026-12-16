"""Runs the frozen exp001/train.py with small, asserted, in-memory text patches. The file on disk is never changed.
  --variant mlm15dyn    EXP002-B: conventional 15% MLM. Only change: the random mask is redrawn every epoch (the frozen mlm15 arm reuses one mask per row).
  --variant mcm_probe   Phase 2: the unchanged mcm objective, with read-only measurements (exp002/probe.py).
All other arguments go to exp001/train.py."""
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]; F = REPO / "exp001/train.py"; src = F.read_text()
i = sys.argv.index("--variant"); v = sys.argv[i + 1]; del sys.argv[i:i + 2]
def sub(a, b):
    global src
    assert src.count(a) == 1, f"patch target found {src.count(a)} times: {a}"; src = src.replace(a, b)
g = {"__name__": "__main__", "__file__": str(F)}
if v == "mlm15dyn":
    sys.argv += ["--arm", "mlm15"]
    sub("np.random.default_rng([seed, i])", 'np.random.default_rng([seed, i, S["ep"]])')      # workers are forked each epoch, so they see the current epoch
    sub("P, A, epochs, a.max_rows,", 'P, A, "mask redrawn every epoch", epochs, a.max_rows,')   # separate checkpoint key
elif v == "mcm_probe":
    sys.argv += ["--arm", "mcm"]; sys.path[:0] = [str(REPO / "experiment/master_xlm/sinoxenic/src"), str(REPO / "exp002")]; import probe; g["probe"] = probe
    sub("return ids, [int(t in sel) for t in range(len(ids))]", "return ids, [int(t in sel) for t in range(len(ids))], i")
    sub("max(len(x) for x, _ in b)", "max(len(x) for x, _, _ in b)"); sub("for j, (x, m) in enumerate(b)", "for j, (x, m, _) in enumerate(b)")
    sub("    return ids, att, msk\n", "    return ids, att, msk, [q for _, _, q in b]\n"); sub("for ids, att, msk in it:", "for ids, att, msk, idx in it:")
    sub("while S[\"ep\"] < epochs and S[\"step\"] < end and not stop:", "probe.start(model, rows, DS(), collate, out, tok)\nwhile S[\"ep\"] < epochs and S[\"step\"] < end and not stop:")
    sub("if jepa: loss, _, _ = model(", "if jepa: loss, pr_, tg_ = model(")
    sub("loss.backward(); gn =", "probe.before(S['step'] + 1, pr_, tg_); loss.backward(); probe.grads(); gn =")
    sub("if jepa: model.update_target()", "if jepa: model.update_target()\n            probe.after(S['step'] + 1, float(loss), float(gn), sch.get_last_lr(), idx, ids, att, msk)")
else: sys.exit("unknown variant")
exec(compile(src, str(F), "exec"), g)
