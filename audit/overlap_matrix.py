"""Training x probe x downstream overlap, including translated examples. Read-only on datasets; inference only.
exact : every pretraining/FT text set vs every probe/eval text set (same normalisation as contamination_audit.py); near-duplicates for probe sets.
ids   : alignment by shared example ids (MLQA, XQuAD/SQuAD, TyDiQA).
xling : LaBSE cosine nearest neighbour, split into same-language and cross-language. Thresholds are calibrated on human-translated twins
        (MLQA test questions, XNLI dev sentences): the lowest cosine where <= 1% of items match a NON-twin. Hits are candidates, written to
        reports/crosslingual_candidates.tsv for review.
Usage: python -I audit/overlap_matrix.py [--only exact ids xling]  -> reports/overlap_{exact,probe_rows,ids,xling}.json"""
import argparse, collections, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ca", HERE / "contamination_audit.py"); ca = importlib.util.module_from_spec(spec); spec.loader.exec_module(ca)
from datasets import load_dataset
RES = {}
def save():  # one file per section, so sections can run in parallel
    for k, v in RES.items(): (ca.REPO / f"reports/overlap_{k}.json").write_text(json.dumps(v, indent=1, ensure_ascii=False))
TL = dict(arabic="ar", bengali="bn", finnish="fi", indonesian="id", korean="ko", russian="ru", swahili="sw", telugu="te", english="en")
def tl(i): return TL[i.split("-")[0]]
def load():
    """name -> list of (lang, text, id)"""
    tr, dv = (load_dataset("google/xtreme", "tydiqa", split=s).to_list() for s in ("train", "validation"))
    qov = ca.jl(ca.REB / "v2/task_cog/tydiqa_qovC/xtreme_cog.jsonl"); sub = ca.jl(ca.REB / "v2/task_cog/mlqa_pairs_dense_1way/xtreme_cog.jsonl"); xn = ca.jl(ca.REB / "sinoxenic/pairs_vi_de_fr.jsonl")
    tp, mp = ca.jl(ca.REB / "v2/why_data/ty_dev_rows.jsonl"), ca.jl(ca.REB / "why_data/mq_xnli_rows.jsonl"); sq = load_dataset("rajpurkar/squad", split="train").to_list()
    two = lambda R: [(r["src"], r["zh"], i) for i, r in enumerate(R)] + [(r["lang"], r["x"], i) for i, r in enumerate(R)]
    A = {"TyDiQA FT train (English): question": [("en", r["question"], r["id"]) for r in tr if r["id"].startswith("english-")], "TyDiQA MCM rows: question": [(r["lang"], r["zh"], r["id"]) for r in qov], "TyDiQA MCM rows: passage sentence": [(r["lang"], r["x"], r["id"]) for r in qov],
         "XNLI MCM rows (vi+de+fr): sentences": two(xn), "MLQA MCM rows: passage sentences": two(sub), "SQuAD FT train: question": [("en", r["question"], r["id"]) for r in sq]}
    B = {"PROBE ty_dev_rows: question": [(r["lang"], r["zh"], r["id"]) for r in tp], "PROBE ty_dev_rows: answer sentence": [(r["lang"], r["x"], r["id"]) for r in tp], "PROBE mq_xnli_rows: sentences": two(mp), "TyDiQA dev: question": [(tl(r["id"]), r["question"], r["id"]) for r in dv]}
    for s in ("dev", "test"): B[f"MLQA {s}: question"] = [(l[0], r["question"], r["id"]) for l, R in ca.mlqa_all(s).items() if l[0] == l[1] for r in R]
    for s in ("dev", "test"): B[f"MLQA {s}: passage sentences"] = [(l, x, i) for l in ("en", "de", "es", "vi", "zh") for i, x in enumerate(sorted(ca.sents(r["context"] for k, R in ca.mlqa_all(s).items() if k[0] == l for r in R)))]
    B["XQuAD: question"] = [(l, r["question"], r["id"]) for l in ("en", "ar", "de", "el", "es", "hi", "ro", "ru", "th", "tr", "vi", "zh") for r in load_dataset("google/xquad", f"xquad.{l}", split="validation")]
    for s in ("dev", "test"):
        R = ca.jl(ca.RAW / f"XNLI-1.0/XNLI-1.0/xnli.{s}.jsonl"); B[f"XNLI {s}: sentences"] = [(r["language"], r[k], f"{r['pairID']}.{k}") for r in R for k in ("sentence1", "sentence2")]
    return A, B, dict(qov=qov, tp=tp, mp=mp, xn=xn, sub=sub, tr=tr, dv=dv, sq=sq)
def exact(A, B, X):
    M = RES["exact"] = {}; pair = lambda R: [r["zh"] + " ## " + r["x"] for r in R]
    for a, RA in A.items():
        for b, RB in B.items():
            r = ca.overlap((t for _, t, _ in RA), (t for _, t, _ in RB), near=b.startswith("PROBE")); M[f"{a} -> {b}"] = r; save()
            print(f"[exact] {a} -> {b}: {r['exact']}/{r['unique_B']} ({r['exact_pct']}%) near={r.get('near_dup', '-')}", flush=True)
    P = RES["probe_rows"] = {}
    for n, f, p in (("TyDiQA MCM rows", "qov", "tp"), ("XNLI MCM rows", "xn", "mp"), ("MLQA MCM rows", "sub", "mp")): P[f"{n} -> {p} whole row"] = ca.overlap(pair(X[f]), pair(X[p]), near=False)
    P["duplicate rows inside each training file"] = {n: dict(rows=len(X[k]), duplicate=len(X[k]) - len({ca.norm(s) for s in pair(X[k])})) for n, k in (("TyDiQA", "qov"), ("XNLI vi+de+fr", "xn"), ("MLQA", "sub"))}
    bad = {ca.norm(r["zh"]) for r in X["qov"]}, {ca.norm(r["x"]) for r in X["qov"]}; P["ty_dev_rows to drop (question or sentence exactly in MCM rows)"] = [r["id"] for r in X["tp"] if ca.norm(r["zh"]) in bad[0] or ca.norm(r["x"]) in bad[1]]; save()
    print("[probe]", {k: (v if not isinstance(v, list) else len(v)) if "exact" not in v else (v["exact"], v["unique_B"]) for k, v in P.items()}, flush=True)
def ids(A, B, X):
    I = RES["ids"] = {}; S = lambda R: {r["id"] for r in R}
    I["TyDiQA MCM row ids in TyDiQA dev"] = len(S(X["qov"]) & S(X["dv"])); I["ty_dev_rows ids in TyDiQA train"] = len(S(X["tp"]) & S(X["tr"])); I["ty_dev_rows ids in TyDiQA dev (all expected)"] = [len(S(X["tp"]) & S(X["dv"])), len(X["tp"])]
    sqd = load_dataset("rajpurkar/squad", split="validation").to_list(); xq = {i for _, _, i in B["XQuAD: question"]}; I["XQuAD ids in SQuAD train / dev / total"] = [len(xq & S(X["sq"])), len(xq & S(sqd)), len(xq)]
    md, mt = ({i for _, _, i in B[f"MLQA {s}: question"]} for s in ("dev", "test")); I["MLQA dev ids in test"] = len(md & mt); I["MLQA dev+test ids in SQuAD train"] = len((md | mt) & S(X["sq"])); n = collections.Counter(i for _, _, i in set((l, 0, i) for l, _, i in B["MLQA test: question"])); I["MLQA test ids by number of languages"] = dict(sorted(collections.Counter(n.values()).items()))
    xd, xt = ({i.rsplit(".", 1)[0] for _, _, i in B[f"XNLI {s}: sentences"]} for s in ("dev", "test")); I["XNLI dev pairIDs / test pairIDs (ids restart per split, so not comparable)"] = [len(xd), len(xt)]; save(); print("[ids]", json.dumps(I), flush=True)
def xling(A, B, X):
    import os, torch; from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("sentence-transformers/LaBSE"); m = AutoModel.from_pretrained("sentence-transformers/LaBSE", torch_dtype=torch.float16).cuda().eval()
    @torch.inference_mode()
    def emb(T):
        o = np.argsort([len(t) for t in T]); E = torch.empty(len(T), 768, dtype=torch.float16, device="cuda")
        for i in range(0, len(T), 512):
            j = o[i:i + 512]; e = tok([T[k] for k in j], padding=True, truncation=True, max_length=96, return_tensors="pt").to("cuda"); E[torch.as_tensor(j, device="cuda")] = torch.nn.functional.normalize(m(**e).pooler_output.float(), dim=-1).half()
        return E
    def uniq(R): return list({(l, ca.norm(t)): (l, t, i) for l, t, i in R if len(ca.norm(t)) >= 8}.values())
    t0 = time.time(); Au = {k: uniq(v) for k, v in A.items() }; Bu = {k: uniq(v) for k, v in B.items()}; EA = {k: emb([t for _, t, _ in v]) for k, v in Au.items()}; EB = {k: emb([t for _, t, _ in v]) for k, v in Bu.items()}; print(f"[xling] embedded {sum(map(len, Au.values())) + sum(map(len, Bu.values()))} texts in {time.time()-t0:.0f}s", flush=True)
    def nn(Eb, Ea, mask=None):
        s, ix = [], []
        for i in range(0, len(Eb), 1024):
            S = Eb[i:i + 1024] @ Ea.T
            if mask is not None: S = S.masked_fill(~mask(i, i + 1024), -1)
            v, j = S.max(1); s.append(v.float().cpu()); ix.append(j.cpu())
        return torch.cat(s).numpy(), torch.cat(ix).numpy()
    X_ = RES["xling"] = dict(model="sentence-transformers/LaBSE", calibration={}, results={}); T = {}
    for kind, key in (("question", "MLQA test: question"), ("sentence", "XNLI dev: sentences")):
        R, E = Bu[key], EB[key]; en = [k for k, r in enumerate(R) if r[0] == "en"]; ot = [k for k, r in enumerate(R) if r[0] != "en"]; pos = {R[k][2]: p for p, k in enumerate(en)}; ot = [k for k in ot if R[k][2] in pos]
        tw = torch.tensor([pos[R[k][2]] for k in ot], device="cuda"); Ee, Eo = E[en], E[ot]; tp = (Eo.float() * Ee[tw].float()).sum(1).cpu().numpy()
        def msk(a, b): M = torch.ones(min(b, len(ot)) - a, len(en), dtype=torch.bool, device="cuda"); M[torch.arange(len(M), device="cuda"), tw[a:b]] = False; return M
        neg, _ = nn(Eo, Ee, msk); g = np.arange(.5, 1, .01); t = next(float(x) for x in g if (neg >= x).mean() <= .01); T[kind] = round(t, 2); X_["calibration"][kind] = dict(source=key, threshold=T[kind], recall_on_human_translations=round(float((tp >= t).mean()), 4), non_twin_match_rate=round(float((neg >= t).mean()), 4), twins=len(ot), corpus=len(en)); print("[xling] calibration", X_["calibration"][kind], flush=True)
    rows = []
    for a in Au:
        la = np.array([r[0] for r in Au[a]])
        for b in Bu:
            kind = "sentence" if "entence" in a and "entence" in b else "question" if "uestion" in a and "uestion" in b else None
            if not kind: continue
            lb = np.array([r[0] for r in Bu[b]]); langs = sorted(set(la) | set(lb)); ca_ = torch.tensor([langs.index(x) for x in la], device="cuda"); cb_ = torch.tensor([langs.index(x) for x in lb], device="cuda"); o = {}
            for mode in ("same", "cross"):
                s, ix = nn(EB[b], EA[a], lambda i, j: (cb_[i:j, None] == ca_[None]) if mode == "same" else (cb_[i:j, None] != ca_[None])); h = np.where(s >= T[kind])[0]; o[mode] = dict(candidates=len(h), pct=round(100 * len(h) / len(lb), 2), by_lang=dict(collections.Counter(lb[h].tolist()).most_common()), distinct_ids=len({Bu[b][k][2] for k in h}))
                rows += [(a, b, mode, f"{s[k]:.3f}", Bu[b][k][0], Bu[b][k][1], Au[a][ix[k]][0], Au[a][ix[k]][1], Bu[b][k][2], Au[a][ix[k]][2]) for k in h]
            X_["results"][f"{a} -> {b}"] = dict(unique_B=len(lb), level=kind, **o); save(); print(f"[xling] {a} -> {b}: n={len(lb)} same={o['same']['candidates']} cross={o['cross']['candidates']} ({o['cross']['pct']}%)", flush=True)
    c = lambda s: " ".join(str(s).split()); (ca.REPO / "reports/crosslingual_candidates.tsv").write_text("train_set\teval_set\tmode\tcosine\teval_lang\teval_text\ttrain_lang\ttrain_text\teval_id\ttrain_id\n" + "".join("\t".join(map(c, r)) + "\n" for r in rows), encoding="utf-8")
if __name__ == "__main__":
    G = dict(exact=exact, ids=ids, xling=xling); ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="+", default=list(G), choices=list(G)); o = ap.parse_args().only; D = load(); print("loaded", {k: len(v) for d in D[:2] for k, v in d.items()}, flush=True)
    for g in o: G[g](*D)
