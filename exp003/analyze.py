"""Phase 3 results on selection.jsonl, with pretraining-seed, fine-tuning-seed and question uncertainty kept separate, plus the MCM collapse check.
Uses whatever seeds are complete. Usage: python -I exp003/analyze.py   -> reports/exp003_results.json"""
import json, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / "experiment/master_xlm/sinoxenic/src"))
import numpy as np
from scipy import stats
from jepa_humor.finetune_xlm import _xtreme_score
R = Path.home() / "research/runs"; FT = [42, 43, 44, 45, 46]; L = dict(arabic="ar", bengali="bn", english="en", finnish="fi", indonesian="id", korean="ko", russian="ru", swahili="sw", telugu="te"); LS = list(L.values())
where = lambda arm, s: {("mcm", 42): R / "exp001/mcm", ("mlm", 42): R / "exp001/mlm", ("mlm15dyn", 42): R / "exp002/mlm15dyn"}.get((arm, s), R / f"exp003/{arm}-s{s}")
ev = [json.loads(l) for l in open(Path.home() / "research/datasets/jepa-humor/exp001/selection.jsonl", encoding="utf-8")]; lang = np.array([L[x["id"].split("-")[0]] for x in ev]); idx = {l: np.where(lang == l)[0] for l in LS}
def load(d):                                                     # [question, fine-tuning seed], rescored and checked against the saved score
    out = []
    for s in FT:
        P, J = (json.load(open(d / f"ft/selection_s{s}{e}.json")) for e in (".preds", "")); v = np.array([_xtreme_score({x["id"]: P[l][x["id"]]}, [{"id": x["id"], "answers": x["answers"]}], l)[1] for x, l in zip(ev, lang)])
        assert all(abs(v[idx[l]].mean() - J["by_lang"][l]["f1"]) < 1e-6 for l in LS); out.append(v)
    return np.array(out).T
ARMS = ("mcm", "mlm15dyn", "mlm", "mcm_rand", "mcm_nomask"); Q = {(a, s): load(where(a, s)) for a in ARMS for s in range(42, 48) if all((where(a, s) / f"ft/selection_s{f}.json").exists() for f in FT)}; base = load(R / "exp002/base")
macro = lambda M: np.mean([M[idx[l]].mean(0) for l in LS], 0); rng = np.random.default_rng(0); G = {}
for l in LS: art = sorted({ev[i]["title"] for i in idx[l]}); w = rng.multinomial(len(art), np.ones(len(art)) / len(art), 10000); G[l] = w @ np.array([[ev[i]["title"] == t for i in idx[l]] for t in art], float)
def t_ci(v): v = np.asarray(v, float); h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5; return [float(v.mean() - h), float(v.mean() + h)]
def gap(A, B):
    D = A - B; v = macro(D); b = np.mean([G[l] @ D[idx[l]].mean(1) / G[l].sum(1) for l in LS], 0)
    return dict(mean=float(v.mean()), per_finetune_seed=[float(x) for x in v], finetune_seeds_won=int((v > 0).sum()), finetune_seed_t95=t_ci(v), question_bootstrap95=[float(x) for x in np.percentile(b, [2.5, 97.5])], by_lang={l: float(D[idx[l]].mean()) for l in LS})
o = dict(plain_xlmr=dict(mean=float(macro(base).mean()), per_finetune_seed=macro(base).tolist()), arms={}, gaps={}, across_pretraining_seeds={}, collapse={})
for (a, s), M in Q.items(): v = macro(M); o["arms"][f"{a}-s{s}"] = dict(mean=float(v.mean()), median=float(np.median(v)), finetune_seed_sd=float(v.std(ddof=1)), per_finetune_seed=v.tolist(), by_lang={l: float(M[idx[l]].mean()) for l in LS})
for b in ("mlm15dyn", "mlm", "mcm_rand", "mcm_nomask", "plain"):
    ss = [s for s in range(42, 48) if ("mcm", s) in Q and (b == "plain" or (b, s) in Q)]; g = {s: gap(Q["mcm", s], base if b == "plain" else Q[b, s]) for s in ss}
    if g: m = [g[s]["mean"] for s in ss]; o["gaps"].update({f"mcm - {b}, pretraining seed {s}": x for s, x in g.items()}); o["across_pretraining_seeds"][f"mcm - {b}"] = dict(n=len(m), seeds=ss, gap_per_seed=m, mean=float(np.mean(m)), t95=t_ci(m) if len(m) >= 3 else f"not reported for n = {len(m)}")
for d in sorted((R / "exp003").glob("mcm*-s*")) + [R / "exp002/mcm_probe"]:
    if not (d / "probe.jsonl").exists(): continue
    P = [json.loads(l) for l in open(d / "probe.jsonl")]; v0, t0 = P[0]["student"]["var"], P[0]["teacher_masked"]["var"]; E = [p for p in P if 0 < p["step"] <= 1000]; m = min(E, key=lambda p: p["student"]["var"]); z = P[-1]; S = [json.loads(l) for l in open(d / "steps.jsonl")]
    o["collapse"][d.name] = dict(near_collapse=any(p["student"]["var"] < .25 * v0 and p["student"]["mean_cos"] > .999 for p in E), min_student_variance=dict(step=m["step"], share_of_start=m["student"]["var"] / v0, mean_cos=m["student"]["mean_cos"], effective_rank=m["student"]["erank"]), lowest_student_teacher_cos=min((1 - p["lag"] / 1000, p["step"]) for p in P),
        last_probe=dict(step=z["step"], student_var=z["student"]["var"], teacher_var=z["teacher_masked"]["var"], mean_cos=z["student"]["mean_cos"], effective_rank=z["student"]["erank"], relative_error=z["fit"]["fvu"], ema_gap=z["ema_gap"], loss=z["fit"]["inv"]), recovered=bool(z["student"]["var"] > 10 * v0 and z["teacher_masked"]["var"] > 10 * t0 and z["fit"]["fvu"] < .5), steps=len(S), clipped_share=float(np.mean([s["gn"] > 1 for s in S])), max_ema_gap=max((p["ema_gap"], p["step"]) for p in P))
(REPO / "reports/exp003_results.json").write_text(json.dumps(o, indent=1))
for k, x in o["arms"].items(): print(f"{k:16s} mean {x['mean']:.2f} median {x['median']:.2f} FT-seed SD {x['finetune_seed_sd']:.2f} {np.round(x['per_finetune_seed'], 2).tolist()}")
for k, x in o["gaps"].items(): print(f"{k}: {x['mean']:+.2f} | FT seeds {x['finetune_seeds_won']}/5, t95 {np.round(x['finetune_seed_t95'], 2).tolist()} | questions {np.round(x['question_bootstrap95'], 2).tolist()} | " + " ".join(f"{l} {y:+.1f}" for l, y in x["by_lang"].items()))
for k, x in o["across_pretraining_seeds"].items(): print(f"ACROSS PRETRAINING SEEDS {k}: n={x['n']} gaps {np.round(x['gap_per_seed'], 2).tolist()} mean {x['mean']:+.2f} t95 {x['t95']}")
for k, x in o["collapse"].items(): print(k, json.dumps(x))
