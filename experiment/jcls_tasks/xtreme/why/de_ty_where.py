"""TESTS D + E, TyDiQA analysis. Per question: F1 averaged over FT seeds 42-46, MCM mask - MCM random gap, 95% bootstrap CIs over questions.
D (where): gap by answer type (same bins as tsne/ty_numplot.py: non-numeric / numeric with 0-2, 3-9, 10+ other numbers in the passage),
   by language, and by question-overlap count of the answer sentence.
E (why): gap under each deletion condition, on all questions and on the bin where D puts the gain (largest-gap bin).
PRE-REGISTERED (WHY_EXPERIMENTS.md):
  D: CONCENTRATED if one bin's CI is above 0 and its gap >= 2x the all-question gap; otherwise SPREAD.
  E: QUESTION-ANCHOR reliance if anchors_del gap < 0.5 x intact gap AND control_del gap >= 0.7 x intact gap.
     CONTENT-WORD reliance if content_del gap < 0.5 x intact gap AND control_del gap >= 0.7 x intact gap.
     Neither -> the gain does not depend on those words.
Output: why/res/de_ty.json"""
import json, re, os, numpy as np
os.environ.setdefault("HF_HOME", "/tmp/tudao/hf_home"); os.environ["HF_DATASETS_OFFLINE"] = "1"
from datasets import load_dataset
from why_common import W, boot_ci
NUM = re.compile(r"\d[\d.,]*")
dv = [r for r in load_dataset("google/xtreme", "tydiqa", split="validation") if not r["id"].startswith("english")]
ids = [r["id"] for r in dv]; COND = ["intact", "anchors_del", "control_del", "content_del"]
F = {a: {c: np.mean([[json.load(open(f"{W}/res/ty_abl/{a}_s{s}.json"))[c][i] for i in ids] for s in range(42, 47)], 0) for c in COND}
     for a in ("mask", "rand")}
gap = {c: F["mask"][c] - F["rand"][c] for c in COND}
nn = np.array([len(set(NUM.findall(r["context"])) - set(NUM.findall(r["answers"]["text"][0]))) for r in dv])
isnum = np.array([bool(NUM.search(r["answers"]["text"][0])) for r in dv]); lang = np.array([i.split("-")[0] for i in ids])
BINS = {"non-numeric": ~isnum, "numeric 0-2 others": isnum & (nn <= 2), "numeric 3-9 others": isnum & (nn >= 3) & (nn <= 9),
        "numeric 10+ others": isnum & (nn >= 10)}
BINS.update({f"lang {l}": lang == l for l in sorted(set(lang))})
def cell(m, c="intact"): g = gap[c][m]; return dict(n=int(m.sum()), mask=round(float(F["mask"][c][m].mean()), 2), rand=round(float(F["rand"][c][m].mean()), 2), gap=round(float(g.mean()), 2), ci=np.round(boot_ci(g), 2).tolist())
allm = np.ones(len(ids), bool); D = {"all": cell(allm), **{k: cell(m) for k, m in BINS.items()}}
types = [k for k in BINS if not k.startswith("lang")]
best = max(types, key=lambda k: D[k]["gap"])
d_read = "CONCENTRATED in " + best if D[best]["ci"][0] > 0 and D[best]["gap"] >= 2 * D["all"]["gap"] else "SPREAD"
E = {scope: {c: cell(m, c) for c in COND} for scope, m in (("all", allm), (best, BINS[best]))}
def e_read(scope):
    e = E[scope]; it = e["intact"]["gap"]; out = []
    if it <= 0: return ["no intact gain in this scope"]
    if e["control_del"]["gap"] >= 0.7 * it:
        if e["anchors_del"]["gap"] < 0.5 * it: out.append("QUESTION-ANCHOR reliance")
        if e["content_del"]["gap"] < 0.5 * it: out.append("CONTENT-WORD reliance")
    return out or ["neither"]
res = dict(D=D, D_reading=d_read, E=E, E_reading={s: e_read(s) for s in E},
           medians_check={a: float(np.median([json.load(open(f"{W}/res/ty_ft/{a}_s{s}.json"))["avg"]["tydiqa"] for s in range(42, 47)])) for a in ("mask", "rand")})
json.dump(res, open(f"{W}/res/de_ty.json", "w"), indent=1); print(json.dumps(res, indent=1))
