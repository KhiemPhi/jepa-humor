"""EXP002 baseline review on selection.jsonl. Rescores every saved prediction file, then compares arms with a paired bootstrap over articles within language.
Usage: python -I exp002/analyze.py   -> reports/exp002_baseline_results.csv, reports/exp002_stats.json"""
import collections, csv, json, sys
from itertools import combinations
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / "experiment/master_xlm/sinoxenic/src"))
import numpy as np
from jepa_humor.finetune_xlm import _xtreme_score
H = Path.home() / "research"; S = [42, 43, 44, 45, 46]; L = dict(arabic="ar", bengali="bn", english="en", finnish="fi", indonesian="id", korean="ko", russian="ru", swahili="sw", telugu="te")
ARMS = {"XLM-R": H / "runs/exp002/base", "MLM-15%": H / "runs/exp002/mlm15dyn", "MLM-content": H / "runs/exp001/mlm", "MCM": H / "runs/exp001/mcm"}; ARMS = {k: v for k, v in ARMS.items() if all((v / f"ft/selection_s{s}.json").exists() for s in S)}
ev = [json.loads(l) for l in open(H / "datasets/jepa-humor/exp001/selection.jsonl", encoding="utf-8")]; lang = np.array([L[x["id"].split("-")[0]] for x in ev]); LS = list(L.values()); idx = {l: np.where(lang == l)[0] for l in LS}
Q, EM, err = {}, {}, 0.0
for a, d in ARMS.items():
    sc = []
    for s in S:
        P, J = (json.load(open(d / f"ft/selection_s{s}{e}.json")) for e in (".preds", "")); sc.append([_xtreme_score({x["id"]: P[l][x["id"]]}, [{"id": x["id"], "answers": x["answers"]}], l) for x, l in zip(ev, lang)])
        err = max([err] + [abs(np.mean([sc[-1][i][1] for i in idx[l]]) - J["by_lang"][l]["f1"]) for l in LS])
    sc = np.array(sc); EM[a], Q[a] = sc[:, :, 0].T, sc[:, :, 1].T       # [question, seed]
assert err < 1e-6, err; macro = lambda M, s=None: float(np.mean([(M[idx[l]] if s is None else M[idx[l], s]).mean() for l in LS]))
rng = np.random.default_rng(0); B = 10000; G = {}
for l in LS:                                                             # one resample of articles per language, shared by every comparison
    art = sorted({ev[i]["title"] for i in idx[l]}); w = rng.multinomial(len(art), np.ones(len(art)) / len(art), B); A = np.array([[ev[i]["title"] == t for i in idx[l]] for t in art], float); G[l] = w @ A
def boot(D): d = D.mean(1); return {l: G[l] @ d[idx[l]] / G[l].sum(1) for l in LS}
ci = lambda b: [float(x) for x in np.percentile(b, [2.5, 97.5])]; out = dict(max_rescoring_error=err, questions=len(ev), arms={}, gaps={})
for a in ARMS:
    v = [macro(Q[a], j) for j in range(5)]; out["arms"][a] = dict(per_seed=v, mean=float(np.mean(v)), median=float(np.median(v)), seed_sd=float(np.std(v, ddof=1)), em=macro(EM[a]), ci=ci(np.mean(list(boot(Q[a]).values()), 0)), by_lang={l: float(Q[a][idx[l]].mean()) for l in LS})
for b, a in combinations(ARMS, 2):
    D = Q[a] - Q[b]; bs = boot(D); v = [macro(D, j) for j in range(5)]
    out["gaps"][f"{a} - {b}"] = dict(mean=float(np.mean(v)), median_diff=out["arms"][a]["median"] - out["arms"][b]["median"], per_seed=v, seeds_won=int(sum(x > 0 for x in v)), ci=ci(np.mean(list(bs.values()), 0)), without_bn_te=float(np.mean([D[idx[l]].mean() for l in LS if l not in ("bn", "te")])), without_bn_te_ci=ci(np.mean([bs[l] for l in LS if l not in ("bn", "te")], 0)), by_lang={l: dict(gap=float(D[idx[l]].mean()), ci=ci(bs[l])) for l in LS})
json.dump(out, open(REPO / "reports/exp002_stats.json", "w"), indent=1)
with open(REPO / "reports/exp002_baseline_results.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["arm", "finetune_seed", "avg_f1", "avg_em"] + [f"f1_{l}" for l in LS])
    for a in ARMS:
        for j, s in enumerate(S): w.writerow([a, s, round(macro(Q[a], j), 4), round(macro(EM[a], j), 4)] + [round(float(Q[a][idx[l], j].mean()), 4) for l in LS])
        o = out["arms"][a]; w.writerow([a, "mean", round(o["mean"], 4), round(o["em"], 4)] + [round(o["by_lang"][l], 4) for l in LS]); w.writerow([a, "median", round(o["median"], 4), ""] + [round(float(np.median(Q[a][idx[l]].mean(0))), 4) for l in LS])
for a, o in out["arms"].items(): print(f"{a:12s} mean {o['mean']:.2f} median {o['median']:.2f} CI {o['ci'][0]:.1f}-{o['ci'][1]:.1f} EM {o['em']:.2f} seeds {np.round(o['per_seed'], 2).tolist()} | " + " ".join(f"{l} {o['by_lang'][l]:.1f}" for l in LS))
for k, o in out["gaps"].items(): print(f"{k}: mean {o['mean']:+.2f} [{o['ci'][0]:+.2f}, {o['ci'][1]:+.2f}] median {o['median_diff']:+.2f} seeds {np.round(o['per_seed'], 2).tolist()} | no bn/te {o['without_bn_te']:+.2f} [{o['without_bn_te_ci'][0]:+.2f}, {o['without_bn_te_ci'][1]:+.2f}] | " + " ".join(f"{l} {x['gap']:+.1f}{'' if x['ci'][0] <= 0 <= x['ci'][1] else '*'}" for l, x in o["by_lang"].items()))
