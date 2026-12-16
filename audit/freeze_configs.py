"""Freeze the matched baseline configurations from the released pretrain.json recipes, and check them.
  python -I audit/freeze_configs.py --write   -> audit/frozen/matched_baselines.json, reports/MATCHED_CONFIG.csv
  python -I audit/freeze_configs.py --check   exit 1 if a comparison differs outside its declared treatment, or code/recipes changed since the freeze
Arguments a recipe does not record are filled with the pretrain_x.py default and listed under "defaulted" (the flag was added after that run)."""
import argparse, ast, csv, hashlib, json, subprocess, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]; S = REPO / "experiment/master_xlm/sinoxenic"; XT = REPO / "experiment/jcls_tasks/xtreme"; PX = S / "pretrain_x.py"; OUT = REPO / "audit/frozen/matched_baselines.json"; SUMS = REPO / "audit/frozen/dataset_files.sha256"
CODE = [PX, S / "src/jepa_humor/jepa.py", S / "ft_mlqa.py", XT / "xtreme_ft.py"]; REB = "research/datasets/jepa-humor/rebuilt/"
ROWS = {"tydiqa_qovC": ("v2/task_cog/tydiqa_qovC/xtreme_cog.jsonl", "clean/tydiqa_qovC.xtreme_cog.jsonl"), "mlqa_pairs_dense_1way": ("v2/task_cog/mlqa_pairs_dense_1way/xtreme_cog.jsonl", "clean/mlqa_pairs_dense_1way.xtreme_cog.jsonl")}
MASK, OBJ = ["mask"], ["obj", "mask", "inv_weight", "std_weight", "cov_weight", "knn", "ema_const", "target_eval"]
C = {  # name: (task, arm A, arm B, allowed differences)
 "TyDiQA MCM mask vs random": ("TyDiQA", "xt_qa_tyC4m8_te", "xt_qarx_tyC4m8_te", MASK), "TyDiQA MCM vs MLM, same mask": ("TyDiQA", "xt_qa_tyC4m8_te", "xt_mlm_tyC4", OBJ), "TyDiQA MLM mask vs random 15%": ("TyDiQA", "xt_mlm_tyC4", "xt_mlm_tyR15", MASK),
 "MLQA MCM mask vs random": ("MLQA", "xt_qa_cpo998_te", "xt_qarx_cpo998_te", MASK), "MLQA MCM vs MLM, same mask": ("MLQA", "xt_qa_cpo998_te", "xt_mlm_cpo_mq", OBJ), "MLQA MLM mask vs random 15%": ("MLQA", "xt_mlm_cpo_mq", "xt_mlm_cpoR15", MASK), "XQuAD MCM mask vs random": ("XQuAD", "xt_qa_cpo_te", "xt_qarx_cpo_te", MASK),
 "PAWS-X MCM mask vs random": ("PAWS-X", "xt_pwOE3_te", "xt_pwRE3_te", ["data"]), "PAWS-X MCM vs MLM": ("PAWS-X", "xt_pwOE3_te", "xt_mlm_pwO", OBJ), "PAN-X MCM mask vs random": ("PAN-X", "xt_pxK95_te", "xt_pxKR95_te", ["data"]), "PAN-X MCM vs MLM": ("PAN-X", "xt_pxK95_te", "xt_mlm_pxK", OBJ),
 "XNLI MCM vs token target": ("XNLI", "j_xn_cls", "x_xn_mask", ["obj"]), "UD-POS MCM vs MLM": ("UD-POS", "xt_xvCk600e4E5_te", "xt_mlm_udR15e6", OBJ), "Tatoeba/BUCC MCM vs MLM": ("Tatoeba", "xt_xv_ema9999_knn150", "xt_mlm_x2enR15", OBJ)}
NOEFFECT = {"out", "log_parts", "save_fracs", "grad_share", "log_tsig", "save_head"}; sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
def recipe(arm): return next(p for p in (XT / "results" / arm / "pretrain.json", XT / "why/res" / arm / "pretrain.json") if p.exists())
def build():
    D = {}
    for n in ast.walk(ast.parse(PX.read_text())):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument": D[n.args[0].value.lstrip("-")] = next((ast.literal_eval(k.value) for k in n.keywords if k.arg == "default"), None)
    L = {k: v for v, k in (l.rstrip("\n").split("  ", 1) for l in open(SUMS))}; arms = {}
    for a in sorted({x for c in C.values() for x in c[1:3]}):
        p = recipe(a); d = json.loads(p.read_text()); key = d["args"]["data"].split("/")[-2]; rows = [dict(file=REB + f, sha256=L[REB + f]) for f in ROWS.get(key, ())]
        arms[a] = dict(recipe=str(p.relative_to(REPO)), recipe_sha256=sha(p), args={**D, **d["args"]}, defaulted=sorted(set(D) - set(d["args"])), steps=d["steps"], masked_frac=d["masked_frac"], epoch_losses=[e["loss"] for e in d["epochs"]], local_rows=dict(zip(("fitted_to_original", "decontaminated"), rows)) or "NOT AVAILABLE: rows and builder not released")
    return dict(commit=subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(), code_sha256={str(p.relative_to(REPO)): sha(p) for p in CODE}, arms=arms, comparisons={k: dict(task=t, a=a, b=b, treatment=al) for k, (t, a, b, al) in C.items()},
      finetune=dict(tydiqa="xtreme_ft.py --task tydiqa: ENGLISH train rows only, lr 3e-5, 3 epochs, bs 32, len 384, warmup 500, wd 1e-4, final model", mlqa_xquad="xtreme_ft.py --task squad: same recipe on SQuAD v1.1", gxlt="ft_mlqa.py: SQuAD v1.1, lr 3e-5, 2 epochs, bs 32, final model", seeds=[42, 43, 44, 45, 46]), pretraining_seeds_per_arm=1)
def diffs(o, c):
    a, b = o["arms"][c["a"]], o["arms"][c["b"]]; d = {k: [a["args"][k], b["args"][k]] for k in a["args"] if a["args"][k] != b["args"][k] and k not in NOEFFECT}; x = {k: v for k, v in d.items() if k not in c["treatment"]}
    if a["steps"] != b["steps"]: x["steps"] = [a["steps"], b["steps"]]
    return d, x, a["masked_frac"], b["masked_frac"]
def check(o):
    bad = 0
    for n, c in o["comparisons"].items(): d, x, ma, mb = diffs(o, c); bad += bool(x); print(f"{'MATCHED ' if not x else 'MISMATCH'} {n}: masked {ma:.3f} vs {mb:.3f}" + (f"; outside treatment: {x}" if x else ""))
    for p, h in o["code_sha256"].items():
        if sha(REPO / p) != h: print("CHANGED since the freeze:", p); bad += 1
    for a, r in o["arms"].items():
        if sha(REPO / r["recipe"]) != r["recipe_sha256"]: print("CHANGED recipe:", a); bad += 1
    L = set(open(SUMS).read().split("\n"))
    for a, r in o["arms"].items():
        for f in r["local_rows"].values() if isinstance(r["local_rows"], dict) else ():
            if f"{f['sha256']}  {f['file']}" not in L: print("row file differs from the manifest:", f["file"]); bad += 1
    return bool(bad)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True); g.add_argument("--write", action="store_true"); g.add_argument("--check", action="store_true"); a = ap.parse_args()
    if a.write:
        o = build(); OUT.write_text(json.dumps(o, indent=1)); ks = [k for k in next(iter(o["arms"].values()))["args"] if k not in NOEFFECT and len({str(r["args"][k]) for r in o["arms"].values()}) > 1]
        with open(REPO / "reports/MATCHED_CONFIG.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["arm", "recipe", "steps", "masked_frac", "pretraining_seeds", *ks, "defaulted_args"])
            for n, r in o["arms"].items(): w.writerow([n, r["recipe"], r["steps"], round(r["masked_frac"], 4), 1, *(r["args"][k] for k in ks), " ".join(r["defaulted"])])
            w.writerow([]); w.writerow(["comparison", "arm A", "arm B", "matched outside treatment", "differences outside treatment", "masked A", "masked B"])
            for n, c in o["comparisons"].items(): d, x, ma, mb = diffs(o, c); w.writerow([n, c["a"], c["b"], "yes" if not x else "NO", json.dumps(x) if x else "", round(ma, 4), round(mb, 4)])
    else: sys.exit(check(json.loads(OUT.read_text())))
