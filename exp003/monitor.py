"""Full-run MCM monitoring: exp002/probe.py's measurements, denser in the first 1,000 steps, plus snapshots that include the EMA teacher.
Read-only and draws no random numbers, so training is identical with or without it. The probe rows are the same 256 as in exp002."""
from copy import deepcopy
import torch, probe as X
from probe import start, before, grads  # noqa: F401  (called by the trainer)
X.SNAP = ()                                                   # exp002's student-only snapshots are replaced by the ones below
BOTH = (250, 500, 1000); STUDENT = (2500, 5000)               # half precision; BOTH = student + teacher + predictor
def after(step, loss, gn, lrs, idx, ids, att, msk):
    X.after(step, loss, gn, lrs, idx, ids, att, msk)          # every step, and the probe every 100 steps
    if step <= 1000 and step % 25 == 0 and step % 100 and step not in (25, 50, 150, 250): X.evaluate(step); X.D["sf"].flush()
    if step in BOTH + STUDENT:
        d = X.D["out"] / f"snap{step}"; deepcopy(X.M.encoder).cpu().half().save_pretrained(d / "encoder")
        if step in BOTH: deepcopy(X.M.target_encoder).cpu().half().save_pretrained(d / "teacher"); torch.save({k: v.half().cpu() for k, v in X.M.predictor.state_dict().items()}, d / "predictor.pt")
