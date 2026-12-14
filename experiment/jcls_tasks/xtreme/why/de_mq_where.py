"""TESTS D + E, MLQA analysis (MCM cognate mask vs MCM random, G-XLT, medians over FT seeds 42-46 per cell).
D (where): gap on the 7 same-language cells, the 42 cross-language cells, the 8 cognate-pair cells, and cells with a language that is in
   NO pretraining row (ar, hi: the rows hold zh/vi/en/de/es); 95% bootstrap CI over cells of the per-cell median gap.
E (why): on the 8 cognate cells, questions with >= 1 context cognate of a question word only (others are unchanged by the deletion), per question (F1 averaged over seeds), gap intact / cog_del / control_del, bootstrap CI over questions.
PRE-REGISTERED (WHY_EXPERIMENTS.md):
  D: CROSS-LINGUAL if cross-language gap CI > 0 and cross gap > same-language gap + 0.5 (as the MLM cognate pair: +1.46 vs -0.09).
     UNSEEN-TRANSFER if the ar/hi-cell gap CI > 0.
  E: COGNATE reliance if cog_del gap < 0.5 x intact gap AND control_del gap >= 0.7 x intact gap (needs intact gap > 0 on these cells).
Output: why/res/de_mq.json"""
import json, numpy as np
from why_common import W, boot_ci
L = ["en", "ar", "de", "es", "hi", "vi", "zh"]; SEEDS = range(42, 47)
G = {a: [json.load(open(f"{W}/res/mq_gxlt/{a}_s{s}.json"))["gxlt"] for s in SEEDS] for a in ("mask", "rand")}
med = {a: {f"{c}-{q}": float(np.median([g[f"{c}-{q}"]["f1"] for g in G[a]])) for c in L for q in L} for a in G}
gap = {k: med["mask"][k] - med["rand"][k] for k in med["mask"]}
COG = ["vi-zh", "zh-vi", "de-en", "en-de", "es-en", "en-es", "es-de", "de-es"]
GROUPS = {"all49": list(gap), "same": [f"{l}-{l}" for l in L], "cross": [k for k in gap if k.split("-")[0] != k.split("-")[1]],
          "cognate_cells": COG, "ar_hi_cells": [k for k in gap if "ar" in k.split("-") or "hi" in k.split("-")]}
D = {g: dict(n_cells=len(ks), gap=round(float(np.mean([gap[k] for k in ks])), 2), ci=np.round(boot_ci([gap[k] for k in ks]), 2).tolist()) for g, ks in GROUPS.items()}
d_read = []
if D["cross"]["ci"][0] > 0 and D["cross"]["gap"] > D["same"]["gap"] + 0.5: d_read.append("CROSS-LINGUAL")
if D["ar_hi_cells"]["ci"][0] > 0: d_read.append("UNSEEN-TRANSFER")
A = {a: [json.load(open(f"{W}/res/mq_abl/{a}_s{s}.json")) for s in SEEDS] for a in ("mask", "rand")}
E = {}
for cond in ("intact", "cog_del", "control_del"):
    gm = []
    for cell in COG:
        ids = A["mask"][0][cell]["_anchored"]   # only questions whose context has >= 1 deletable cognate (same set for every arm/seed)
        f = {a: np.mean([[A[a][j][cell][cond][i] for i in ids] for j in range(5)], 0) for a in A}; gm.append(f["mask"] - f["rand"])
    g = np.concatenate(gm); E[cond] = dict(n=len(g), gap=round(float(g.mean()), 2), ci=np.round(boot_ci(g), 2).tolist())
it = E["intact"]["gap"]
e_read = ("COGNATE reliance" if it > 0 and E["cog_del"]["gap"] < 0.5 * it and E["control_del"]["gap"] >= 0.7 * it
          else "no intact gain on cognate cells" if it <= 0 else "no cognate reliance")
res = dict(cell_gap=gap, D=D, D_reading=d_read or ["neither"], E=E, E_reading=e_read,
           all49_median={a: float(np.median([g["avg_f1_all49"] for g in G[a]])) for a in G})
json.dump(res, open(f"{W}/res/de_mq.json", "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "cell_gap"}, indent=1))
