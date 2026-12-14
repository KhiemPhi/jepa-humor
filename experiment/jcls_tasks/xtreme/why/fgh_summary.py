"""Collect every WHY test result into why/res/SUMMARY.json and print a one-line verdict per test (WHY_EXPERIMENTS.md).
Missing results are reported as 'not run yet'. TyDiQA medians: avg F1 over the 9 GoldP languages (xtreme_ft.py 'avg'), FT seeds 42-46.
F PRE-REGISTERED: MASK CAUSES THE GAIN if mask (55.05) - no-mask >= 0.9; if no-mask >= mask - 0.3 the mask is not needed.
G PRE-REGISTERED: DOSE-RESPONSE if medians rise with the content-word share (0 -> .33 -> .67 -> 1): Spearman >= 0.8 over the 4 points."""
import json, glob, os, numpy as np
from scipy.stats import spearmanr
from why_common import W, X
def med(d, key="tydiqa"):
    v = [json.load(open(f))["avg"][key] for f in sorted(glob.glob(f"{d}/tydiqa_s4*.json"))]
    return (float(np.median(v)), len(v)) if v else (None, 0)
S = {}
for name, f in (("A", "a_gradshare.json"), ("BC_ty", "bc_ty.json"), ("BC_mq", "bc_mq.json"), ("DE_ty", "de_ty.json"), ("DE_mq", "de_mq.json"), ("H", "h_emasignal.json")):
    p = f"{W}/res/{f}"; S[name] = json.load(open(p)) if os.path.exists(p) else "not run yet"
mask, nm = med(f"{X}/results/xt_qa_tyC4m8_te"); rand, nr = med(f"{X}/results/xt_qarx_tyC4m8_te")
nomask, nn = med(f"{W}/res/f_ty_nomask")
S["F"] = dict(mask=mask, rand=rand, rand_n=nr, nomask=nomask, nomask_n=nn,
              verdict=None if nomask is None or nn < 5 else ("MASK CAUSES THE GAIN" if mask - nomask >= 0.9 else "MASK NOT NEEDED" if nomask >= mask - 0.3 else "UNCLEAR"))
pts = [(1.0, mask, nm), (0.67, *med(f"{W}/res/g_mix67")), (0.33, *med(f"{W}/res/g_mix33")), (0.0, rand, nr)]
S["G"] = dict(points=[dict(content_share=c, median=m, n=n) for c, m, n in pts])
if all(m is not None and n == 5 for _, m, n in pts):
    rho = float(spearmanr([c for c, _, _ in pts], [m for _, m, _ in pts]).correlation); S["G"].update(spearman=rho, verdict="DOSE-RESPONSE" if rho >= 0.8 else "NO DOSE-RESPONSE")
json.dump(S, open(f"{W}/res/SUMMARY.json", "w"), indent=1)
for k, v in S.items():
    if isinstance(v, str): print(k, v); continue
    print(k, {"A": lambda: {a: r["passes"] for a, r in v.items()}, "BC_ty": lambda: v["reading"], "BC_mq": lambda: v["reading"],
              "DE_ty": lambda: (v["D_reading"], v["E_reading"]), "DE_mq": lambda: (v["D_reading"], v["E_reading"]),
              "H": lambda: v["verdict"], "F": lambda: v, "G": lambda: v}[k]())
