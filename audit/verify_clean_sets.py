"""Check rebuilt/clean/ with the audit's own overlap functions (contamination_audit.py), not the builder's rules. Exit 1 on any overlap except the checks marked must=False (template sentences).
Usage: python -I audit/verify_clean_sets.py [--only tydiqa mlqa xnli]  -> reports/clean_sets_verification.json"""
import argparse, importlib.util, json, sys
from pathlib import Path
s = importlib.util.spec_from_file_location("ca", Path(__file__).resolve().parent / "contamination_audit.py"); ca = importlib.util.module_from_spec(s); s.loader.exec_module(ca); C = ca.REB / "clean"; OUT = ca.REPO / "reports/clean_sets_verification.json"; R = json.loads(OUT.read_text()) if OUT.exists() else {}; bad = 0
def chk(n, A, B, near=True, must=True):
    global bad; r = ca.overlap(A, B, near); k = r["exact"] + r.get("near_dup", 0); bad += bool(must and k); R[n] = r; OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False)); print(("ok  " if not k else "FAIL" if must else "info"), n, f"exact={r['exact']} near={r.get('near_dup','-')} of {r['unique_B']}", flush=True)
def tydiqa():
    from datasets import load_dataset
    global bad; dv = load_dataset("google/xtreme", "tydiqa", split="validation").to_list(); raw = {r["id"]: r for r in load_dataset("google/xtreme", "tydiqa", split="train")}; tr = ca.jl(C / "tydiqa_goldp_train.clean.jsonl"); m = ca.jl(C / "tydiqa_qovC.xtreme_cog.jsonl"); pr = ca.jl(ca.REB / "v2/why_data/ty_dev_rows.jsonl"); old = {json.dumps(r) for r in ca.jl(ca.REB / "v2/task_cog/tydiqa_qovC/xtreme_cog.jsonl")}
    for n, v in (("kept train rows are unmodified", all(raw[r["id"]] == r for r in tr)), ("kept MCM rows are unmodified", all(json.dumps(r) in old for r in m)), ("MCM ids all in clean train", {r["id"] for r in m} <= {r["id"] for r in tr}), ("no shared ids", not {r["id"] for r in tr} & {r["id"] for r in dv})): print("ok  " if v else "FAIL", n); bad += not v
    q, c = (lambda X, k: [r[k] for r in X]), None
    chk("clean train question -> dev question", q(tr, "question"), q(dv, "question")); chk("clean train context -> dev context", q(tr, "context"), q(dv, "context")); chk("clean MCM question -> probe question", q(m, "zh"), q(pr, "zh")); chk("clean MCM sentence -> probe sentence", q(m, "x"), q(pr, "x")); chk("clean MCM sentence -> dev passage sentences", q(m, "x"), ca.sents(q(dv, "context")), near=False)
    chk("same, near (Telugu village boilerplate with different numbers)", q(m, "x"), ca.sents(q(dv, "context")), must=False)
    chk("clean train passage sentences -> dev passage sentences", ca.sents(q(tr, "context")), ca.sents(q(dv, "context")), near=False, must=False)
def mlqa():
    from datasets import load_dataset
    m = [s for r in ca.jl(C / "mlqa_pairs_dense_1way.xtreme_cog.jsonl") for s in (r["zh"], r["x"])]
    for sp in ("dev", "test"): X = [r for v in ca.mlqa_all(sp).values() for r in v]; chk(f"clean MLQA rows -> MLQA {sp} passage sentences", m, ca.sents(r["context"] for r in X)); chk(f"clean MLQA rows -> MLQA {sp} questions", m, {r["question"] for r in X})
    X = [r for l in ("en", "de", "es", "vi", "zh") for r in load_dataset("google/xquad", f"xquad.{l}", split="validation")]; chk("clean MLQA rows -> XQuAD passage sentences", m, ca.sents(r["context"] for r in X)); chk("clean MLQA rows -> XQuAD questions", m, {r["question"] for r in X})
def xnli():
    P = {n: ca.jl(C / f"{n}.jsonl") for n in ("mq_xnli_heldout_mt", "mq_xnli_heldout_human")}; two = lambda X: [r[k] for r in X for k in ("zh", "x")]; tr = two(ca.jl(ca.REB / "sinoxenic/pairs_vi_de_fr.jsonl")); tq = two(ca.jl(ca.REB / "v2/task_cog/mlqa_pairs_dense_1way/xtreme_cog.jsonl")) + two(ca.jl(ca.REB / "v2/task_cog/tydiqa_qovC/xtreme_cog.jsonl"))
    for n, X in P.items():
        chk(f"XNLI pretraining rows -> {n}", tr, two(X)); chk(f"v2 MLQA + v2 TyDiQA rows -> {n}", tq, two(X))
        ok = all(len(r["x_spans"]) == len(r["zh_spans"]) > 0 and all(0 <= a < b <= len(r["x"]) for a, b in r["x_spans"]) and all(0 <= a < b <= len(r["zh"]) for a, b in r["zh_spans"]) for r in X); global bad; bad += not ok; print("ok  " if ok else "FAIL", n, "spans valid")
    d = ca.RAW / "XNLI-MT-1.0/XNLI-MT-1.0/multinli"; chk("ALL MNLI-MT train (zh vi en de) -> mq_xnli_heldout_human", (s for l in ("zh", "vi", "en", "de") for ln in open(d / f"multinli.train.{l}.tsv", encoding="utf-8") for s in ln.rstrip("\n").split("\t")[:2]), two(P["mq_xnli_heldout_human"]))
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="+", default=["tydiqa", "mlqa", "xnli"]); [globals()[g]() for g in ap.parse_args().only]; print("FAILED" if bad else "ALL CHECKS PASSED"); sys.exit(bool(bad))
