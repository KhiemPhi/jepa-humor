"""Data-contamination audit. Read-only on all datasets. Each check compares a reference set A (data the model is trained / selected on) with an
evaluation set B and reports how many UNIQUE B items are also in A: exact (NFKC, lowercase, punctuation+whitespace removed) and near-duplicate
(char-5-gram Jaccard >= 0.8 through 64-perm MinHash LSH, verified exactly; LSH recall at J=0.8 is ~0.9998, so counts are slight lower bounds).
'level' separates text/passage overlap from question, question+answer and text+label leakage.
Usage: python audit/contamination_audit.py [--only tydiqa mlqa xnli xquad glue advglue superglue tapt dpr wiki]  -> reports/contamination_results.json"""
import argparse, collections, gzip, json, os, re, sys, time, unicodedata, zlib
from pathlib import Path
import numpy as np
os.environ.setdefault("HF_HOME", str(Path.home() / "research/cache/huggingface"))
from datasets import load_dataset
REPO = Path(__file__).resolve().parents[1]; ROOT = Path(os.environ.get("JEPA_DATA", Path.home() / "research/datasets/jepa-humor")); RAW, REB = ROOT / "raw", ROOT / "rebuilt"
OUT = REPO / "reports/contamination_results.json"; RES = json.loads(OUT.read_text()) if OUT.exists() else {}
def norm(s): return "".join(c for c in unicodedata.normalize("NFKC", str(s)).lower() if c.isalnum() or unicodedata.category(c)[0] == "M")
rs = np.random.RandomState(0); PR = (1 << 31) - 1; PA = rs.randint(1, PR, 64, dtype=np.int64)[:, None]; PB = rs.randint(0, PR, 64, dtype=np.int64)[:, None]
def shing(s): return {zlib.crc32(s[i:i + 5].encode()) & 0x3FFFFFFF for i in range(max(1, len(s) - 4))}
def bands(sh):
    h = np.fromiter(sh, np.int64); m = ((PA * h + PB) % PR).min(1).reshape(16, 4); return [(i, m[i].tobytes()) for i in range(16)]
def overlap(A, B, near=True, minlen=12):
    """A, B: iterables of raw strings (already joined for pair/label levels)."""
    a = {n for n in map(norm, A) if n}; b = {n: r for r in B if (n := norm(r))}; ex = {n for n in b if n in a}
    o = dict(unique_A=len(a), unique_B=len(b), exact=len(ex), exact_pct=round(100 * len(ex) / max(1, len(b)), 2)); nd = set(); eg = []
    if near:
        idx = collections.defaultdict(list); bl = [n for n in b if n not in ex and len(n) >= minlen]; S = [shing(n) for n in bl]
        for j, s in enumerate(S):
            for k in bands(s): idx[k].append(j)
        for t in a:
            if len(t) < minlen or not idx: continue
            s = shing(t); seen = set()
            for k in bands(s):
                for j in idx.get(k, ()):
                    if j in seen or j in nd: continue
                    seen.add(j); i = len(s & S[j])
                    if i / (len(s) + len(S[j]) - i) >= .8: nd.add(j); eg.append([b[bl[j]][:160], t[:160]]) if len(eg) < 3 else None
        o.update(near_dup=len(nd), exact_or_near_pct=round(100 * (len(ex) + len(nd)) / max(1, len(b)), 2), near_examples=eg)
    o["exact_examples"] = [b[n][:160] for n in list(ex)[:3]]; return o
def add(g, name, level, A, B, near=True, note=None):
    t = time.time(); r = dict(level=level, **overlap(A, B, near)); r.update({"note": note} if note else {}); RES.setdefault(g, {})[name] = r; OUT.parent.mkdir(exist_ok=True); OUT.write_text(json.dumps(RES, indent=1, ensure_ascii=False))
    print(f"[{g}] {name} ({level}): B={r['unique_B']} exact={r['exact']} ({r['exact_pct']}%) near={r.get('near_dup', '-')} [{time.time()-t:.0f}s]", flush=True)
def info(g, name, v): RES.setdefault(g, {})[name] = v; OUT.write_text(json.dumps(RES, indent=1, ensure_ascii=False)); print(f"[{g}] {name}: {json.dumps(v, ensure_ascii=False)[:400]}", flush=True)
SENT = re.compile(r"(?<=[.!?。！？।])\s*")
def sents(txts, n=25): return {s.strip() for t in txts for s in SENT.split(t) if len(norm(s)) >= n}
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8")]
def ans(r): return r["answers"]["text"][0]
def squadlike(p):
    return [dict(id=x["id"], title=a.get("title", ""), context=q["context"], question=x["question"], answer=x["answers"][0]["text"]) for a in json.load(open(p))["data"] for q in a["paragraphs"] for x in q["qas"]]
def tydiqa():
    tr, dv = (load_dataset("google/xtreme", "tydiqa", split=s).to_list() for s in ("train", "validation")); R = jl(REB / "task_cog/tydiqa_qovC/xtreme_cog.jsonl"); ne = [r for r in dv if not r["id"].startswith("english")]
    for lab, B in (("dev", dv), ("dev_nonEnglish", ne)):
        add("tydiqa", f"FT train question -> {lab}", "question", (r["question"] for r in tr), (r["question"] for r in B))
        add("tydiqa", f"FT train context -> {lab}", "passage", (r["context"] for r in tr), (r["context"] for r in B))
        add("tydiqa", f"FT train Q+answer -> {lab}", "question+answer", (r["question"] + " ## " + ans(r) for r in tr), (r["question"] + " ## " + ans(r) for r in B), near=False)
    add("tydiqa", "MCM rows question (rebuilt qovC) -> dev_nonEnglish", "question", (r["zh"] for r in R), (r["question"] for r in ne))
    add("tydiqa", "MCM rows answer-sentence (rebuilt qovC) -> sentences of dev_nonEnglish contexts", "sentence", (r["x"] for r in R), sents(r["context"] for r in ne))
    info("tydiqa", "row construction", dict(rows=len(R), train_questions=len(tr), note="each MCM row = question + the passage sentence CONTAINING THE GOLD ANSWER (build_heldout.py:9): supervised answer location from the FT train split enters pretraining"))
def mlqa_all(split):
    d = RAW / f"MLQA_V1_zip/MLQA_V1/MLQA_V1/{split}"; return {tuple(re.findall(r"context-(\w+)-question-(\w+)\.json", p.name)[0]): squadlike(p) for p in sorted(d.glob("*.json"))}
def mlqa():
    T, D = mlqa_all("test"), mlqa_all("dev"); sq = load_dataset("rajpurkar/squad", split="train").to_list(); L = ("en", "ar", "de", "es", "hi", "vi", "zh"); sub = jl(REB / "task_cog/mlqa_pairs_dense_1way.SUBSTITUTE/xtreme_cog.jsonl")
    add("mlqa", "SQuAD train question -> MLQA test en", "question", (r["question"] for r in sq), (r["question"] for r in T[("en", "en")]))
    add("mlqa", "SQuAD train context sentences -> MLQA test en context sentences", "sentence", sents(r["context"] for r in sq), sents(r["context"] for r in T[("en", "en")]))
    st = {norm(r["title"]) for r in sq}; tt = {norm(r["title"]) for r in T[("en", "en")]}; info("mlqa", "shared article titles SQuAD train / MLQA test en", dict(shared=len(st & tt), mlqa_titles=len(tt), squad_titles=len(st)))
    for l in L:
        add("mlqa", f"MLQA dev question -> test ({l})", "question", (r["question"] for r in D[(l, l)]), (r["question"] for r in T[(l, l)]))
        add("mlqa", f"MLQA dev context -> test ({l})", "passage", (r["context"] for r in D[(l, l)]), (r["context"] for r in T[(l, l)]))
    for l in ("zh", "vi", "en", "de", "es"):
        add("mlqa", f"SUBSTITUTE rows -> MLQA test question ({l})", "question", (r[k] for r in sub for k, g in (("zh", "src"), ("x", "lang")) if r[g] == l), (r["question"] for r in T[(l, l)]))
    # what if the undocumented original rows came from MLQA itself?
    sys.path.insert(0, str(REPO / "audit")); import rebuild_mcm_rows as rb; c = {}
    for sp, S in (("dev", D), ("test", T)):
        for a, x in (("zh", "vi"), ("en", "de"), ("en", "es"), ("de", "es")):
            q = {r["id"]: r["question"] for r in S[(x, x)]}; ps = {(r["question"], q[r["id"]], a, x) for r in S[(a, a)] if r["id"] in q}; c[f"{sp} {a}-{x}"] = [len(ps), sum(rb.make_row(p) is not None for p in ps)]
    info("mlqa", "scenario: parallel MLQA question pairs [all, with >=1 cognate]", dict(counts=c, total_dev=sum(v[1] for k, v in c.items() if k[0] == "d"), total_test=sum(v[1] for k, v in c.items() if k[0] == "t"), note="a_gradshare.sh:13 samples 6,400 rows from the original file, so it holds >= 6,400 rows"))
    par = {r["id"] for r in T[("en", "en")]}; info("mlqa", "parallel ids: share of each language's MLQA test questions whose English twin is in MLQA test", {l: round(100 * np.mean([r["id"] in par for r in T[(l, l)]]), 1) for l in L})
def xnli():
    b = RAW / "XNLI-MT-1.0/XNLI-MT-1.0/multinli"; ev = {s: jl(RAW / f"XNLI-1.0/XNLI-1.0/xnli.{s}.jsonl") for s in ("dev", "test")}; sys.path.insert(0, str(REPO / "audit")); import rebuild_mcm_rows as rb
    for l in ("en", "zh", "vi", "de", "es", "fr"):
        f = rb.detok_zh if l == "zh" else (lambda s: s); tr = [x.rstrip("\n").split("\t") for x in open(b / f"multinli.train.{l}.tsv", encoding="utf-8")][1:]; E = [r for r in ev["test"] if r["language"] == l]
        add("xnli", f"MNLI-MT train sentences -> XNLI test sentences ({l})", "sentence", (f(s) for r in tr for s in r[:2]), (s for r in E for s in (r["sentence1"], r["sentence2"])))
        add("xnli", f"MNLI-MT train premise+hypothesis -> XNLI test ({l})", "pair", (f(r[0]) + " ## " + f(r[1]) for r in tr if len(r) > 1), (r["sentence1"] + " ## " + r["sentence2"] for r in E), near=False)
        add("xnli", f"XNLI dev -> test sentences ({l})", "sentence", (s for r in ev["dev"] if r["language"] == l for s in (r["sentence1"], r["sentence2"])), (s for r in E for s in (r["sentence1"], r["sentence2"])), near=False)
    A = {tuple(json.dumps(r[k]) for k in ("zh", "x")) for r in jl(REB / "sinoxenic/pairs_vi_de.jsonl")}; H = jl(REB / "why_data/mq_xnli_rows.jsonl"); info("xnli", "WHY B/C 'held-out' mq rows contained in the XNLI pretraining file", dict(contained=sum(tuple(json.dumps(r[k]) for k in ("zh", "x")) in A for r in H), of=len(H), note="by construction in build_heldout.py:46; held out from the MLQA rows only, NOT from section-14 encoders pretrained on pairs_*"))
def xquad():
    sq = {s: load_dataset("rajpurkar/squad", split=s).to_list() for s in ("train", "validation")}; x = load_dataset("google/xquad", "xquad.en", split="validation").to_list()
    for s in sq:
        add("xquad", f"SQuAD {s} context -> XQuAD en", "passage", (r["context"] for r in sq[s]), (r["context"] for r in x)); add("xquad", f"SQuAD {s} question -> XQuAD en", "question", (r["question"] for r in sq[s]), (r["question"] for r in x))
    add("xquad", "SQuAD train context -> SQuAD dev", "passage", (r["context"] for r in sq["train"]), (r["context"] for r in sq["validation"]))
F = dict(cola=["sentence"], sst2=["sentence"], mrpc=["sentence1", "sentence2"], qqp=["question1", "question2"], stsb=["sentence1", "sentence2"], mnli=["premise", "hypothesis"], qnli=["question", "sentence"], rte=["sentence1", "sentence2"], wnli=["sentence1", "sentence2"])
def glue():
    for t, f in F.items():
        d = load_dataset("nyu-mll/glue", t); j = lambda r: " ## ".join(r[k] for k in f)
        for v in (["validation"] if t != "mnli" else ["validation_matched", "validation_mismatched"]):
            tr, dv = d["train"].to_list(), d[v].to_list(); add("glue", f"{t} train -> {v}", "full input", map(j, tr), map(j, dv), near=t != "mnli"); add("glue", f"{t} train -> {v} +label", "input+label", (j(r) + f" ## {r['label']}" for r in tr), (j(r) + f" ## {r['label']}" for r in dv), near=False)
def advglue():
    J = json.load(open(REPO / "src/jepa_humor/test_ann.json")); M = {"mnli-mm": ("mnli", "validation_mismatched"), "mnli": ("mnli", "validation_matched")}
    for k in ("sst2", "qqp", "mnli", "mnli-mm", "qnli", "rte"):
        t, v = M.get(k, (k, "validation")); f = F[t]; B = [r for r in J[k] if r.get("method") != "glue"]; d = load_dataset("nyu-mll/glue", t); o = [r for r in B if all(f"original_{x}" in r or x in r for x in f)]
        info("advglue", f"{k} fields", dict(n=len(B), keys=sorted(B[0]), methods=collections.Counter(r.get("method") for r in B).most_common(8)))
        for s, src in ((v, "GLUE dev (used for model selection)"), ("train", "GLUE train (used for FT + JEPA pretraining)")):
            A = d[s].to_list(); add("advglue", f"{src} {t}/{s} -> AdvGLUE test {k}: any field", "sentence (unperturbed side or original)", (r[x] for r in A for x in f), (r[x] for r in B for x in f))
            ok = [x for x in f if any(r.get(f"original_{x}") for r in B)]
            if ok: add("advglue", f"{src} {t}/{s} -> AdvGLUE ORIGINAL text {k}", "pre-perturbation source", (r[x] for r in A for x in f), (r[f"original_{x}"] for r in B for x in ok if r.get(f"original_{x}")), near=False)
def superglue():
    for t, f in dict(boolq=["question", "passage"], cb=["premise", "hypothesis"], copa=["premise", "choice1", "choice2"], rte=["premise", "hypothesis"], wic=["sentence1", "sentence2", "word"], wsc=["text", "span1_text", "span2_text"], multirc=["paragraph", "question", "answer"]).items():
        d = load_dataset("aps/super_glue", t); j = lambda r: " ## ".join(str(r[k]) for k in f); add("superglue", f"{t} train -> validation", "full input", map(j, d["train"].to_list()), map(j, d["validation"].to_list()), near=t != "multirc")
def tapt():
    for p in sorted((RAW / "dont_stop_pretraining").iterdir()):
        S = {s: jl(p / f"{s}.jsonl") for s in ("train", "dev", "test")}; tx = lambda r: r.get("text") or r.get("sentence") or ""; lb = lambda r: tx(r) + f" ## {r.get('label')}"; big = len(S["train"]) > 60000
        for e in ("dev", "test"): add("tapt", f"{p.name} train -> {e}", "text", map(tx, S["train"]), map(tx, S[e]), near=not big); add("tapt", f"{p.name} train -> {e} +label", "text+label", map(lb, S["train"]), map(lb, S[e]), near=False)
def dpr():
    Q = {}
    for d in ("nq", "trivia", "webquestions", "curatedtrec"):
        Q[d] = [json.loads("{" + l.strip().rstrip(",") + "}")["question"] for l in gzip.open(RAW / f"dpr/biencoder-{d}-train.json.gz", "rt", encoding="utf-8") if l.lstrip().startswith('"question":')]; info("dpr", f"{d} train questions", len(Q[d]))
    allq = [q for v in Q.values() for q in v]
    for p in sorted(x for x in (RAW / "beir_zip").rglob("queries.jsonl") if "__MACOSX" not in str(x)):
        n = p.parent.name; qr = p.parent / "qrels" / ("dev.tsv" if n == "msmarco" else "test.tsv")
        if not qr.exists(): continue
        ids = {l.split("\t")[0] for l in open(qr)}; add("dpr", f"DPR train questions -> BEIR {n} test queries", "question", allq, (r["text"] for r in jl(p) if r["_id"] in ids))
def wiki():
    from datasets import load_from_disk
    root = Path(os.environ.get("HF_DATASETS_CACHE") or Path.home() / ".cache/huggingface/datasets") / "capped_subsets"; w = load_from_disk(str(next(root.glob("*__n10000")))); T = mlqa_all("test"); by = collections.defaultdict(list)
    for r in w: by[r["lang"].split(".")[1]].append(r["text"])
    for l in ("en", "es", "de", "ar", "vi", "zh", "hi"): add("wiki", f"wiki cap10k -> MLQA test context sentences ({l})", "sentence", sents(by[l]), sents(r["context"] for r in T[(l, l)]), near=False)
    for l in ("en", "es", "de", "el", "ru", "tr", "ar", "vi", "th", "zh", "hi"): add("wiki", f"wiki cap10k -> XQuAD context sentences ({l})", "sentence", sents(by[l]), sents(load_dataset("google/xquad", f"xquad.{l}", split="validation")["context"]), near=False)
if __name__ == "__main__":
    G = dict(tydiqa=tydiqa, mlqa=mlqa, xnli=xnli, xquad=xquad, glue=glue, advglue=advglue, superglue=superglue, tapt=tapt, dpr=dpr, wiki=wiki); ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="+", default=list(G), choices=list(G))
    for g in ap.parse_args().only:
        try: G[g]()
        except Exception as e: info(g, "ERROR", repr(e)[:400])
