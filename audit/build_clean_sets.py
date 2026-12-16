"""Build decontaminated TyDiQA files and held-out XNLI probes NEXT TO the frozen files (nothing is overwritten or deleted).
  tydiqa : drop TRAIN rows that overlap dev, so dev stays the standard benchmark. A train row is dropped if, against any dev row, it has
           id | question | near_question (char-5-gram Jaccard >= .8) | passage (exact or near) | answer_sentence (its gold-answer sentence is in a dev
           passage or equals a dev answer sentence) | same_answer (same language, LaBSE >= .75, same answer) | translated (other language, LaBSE >= .86) |
           translated_answer (other language, question LaBSE >= .75 and answer LaBSE >= .70) | translated_number (same, answers share a 3+ digit number). Rules favour dropping too much over too little.
  mlqa   : drop v2 MLQA rows sharing a sentence (exact or near) with MLQA dev/test or XQuAD.
  xnli   : probe A = cognate pairs from MNLI-MT train whose example shares no sentence, in any of six languages, with any pretraining pair file;
           probe B = cognate pairs from XNLI DEV (human translations), clean for any encoder pretrained on any sample of MNLI-MT train.
Usage: python -I audit/build_clean_sets.py [--only tydiqa mlqa xnli] [--dry]   -> rebuilt/clean/, reports/clean_sets.json"""
import argparse, collections, importlib.util, json, random, re, sys, unicodedata
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
def imp(n): s = importlib.util.spec_from_file_location(n, HERE / f"{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
ca, rb = imp("contamination_audit"), imp("rebuild_mcm_rows"); norm = ca.norm; OUT = ca.REB / "clean"; REP = ca.REPO / "reports/clean_sets.json"; T_X, T_LOW, T_A, T_S = .86, .75, .70, .85
REPORT = json.loads(REP.read_text()) if REP.exists() else {}
def dump(name, rows):
    OUT.mkdir(parents=True, exist_ok=True); p = OUT / name; p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"); print("wrote", p, len(rows), flush=True)
_M = []
@torch.inference_mode()
def emb(T):
    from transformers import AutoModel, AutoTokenizer
    if not _M: _M.extend([AutoTokenizer.from_pretrained("sentence-transformers/LaBSE"), AutoModel.from_pretrained("sentence-transformers/LaBSE", dtype=torch.float16).cuda().eval()])
    tok, m = _M; o = np.argsort([len(t) for t in T]); E = torch.empty(len(T), 768, dtype=torch.float16, device="cuda")
    for i in range(0, len(T), 512):
        j = o[i:i + 512]; e = tok([T[k] for k in j], padding=True, truncation=True, max_length=96, return_tensors="pt").to("cuda"); E[torch.as_tensor(j, device="cuda")] = torch.nn.functional.normalize(m(**e).pooler_output.float(), dim=-1).half()
    return E
def near_hits(A, B):
    """indices of A with a near-duplicate (Jaccard >= .8) in B"""
    B = [ca.shing(n) for n in {norm(b) for b in B} if len(n) >= 12]; idx = collections.defaultdict(list); hit = set()
    for j, s in enumerate(B):
        for k in ca.bands(s): idx[k].append(j)
    for i, a in enumerate(A):
        n = norm(a)
        if len(n) < 12: continue
        s = ca.shing(n)
        for j in {j for k in ca.bands(s) for j in idx.get(k, ())}:
            c = len(s & B[j])
            if c / (len(s) + len(B[j]) - c) >= .8: hit.add(i); break
    return hit
def near_any(A, B):
    """indices of A (small) with a near-duplicate in B (large); indexes A, so memory stays small"""
    S = [ca.shing(n) if len(n := norm(a)) >= 12 else None for a in A]; idx = collections.defaultdict(list); hit = set()
    for i, s in enumerate(S):
        if s: [idx[k].append(i) for k in ca.bands(s)]
    for t in {norm(b) for b in B}:
        if len(t) < 12: continue
        s = ca.shing(t)
        for i in {i for k in ca.bands(s) for i in idx.get(k, ())} - hit:
            c = len(s & S[i])
            if c / (len(s) + len(S[i]) - c) >= .8: hit.add(i)
    return hit
def nums(s): return set(re.findall(r"\d{3,}", "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in s)))
def calibrate():
    """share of human-translated MLQA twins the translated_* rules would catch"""
    T = ca.mlqa_all("test"); en = {r["id"]: r for r in T[("en", "en")]}; P = [(en[r["id"]], r) for l in ("ar", "de", "es", "hi", "vi", "zh") for r in T[(l, l)]]; f = lambda k: (emb([a[k] for a, _ in P]).float() * emb([b[k] for _, b in P]).float()).sum(1).cpu().numpy(); q, a = f("question"), f("answer"); n = np.array([bool(nums(x["answer"]) & nums(y["answer"])) for x, y in P])
    return dict(question_only=round(float((q >= T_X).mean()), 3), all_rules=round(float(((q >= T_X) | ((q >= T_LOW) & ((a >= T_A) | n))).mean()), 3))
def tydiqa(dry):
    from datasets import load_dataset
    tr, dv = (load_dataset("google/xtreme", "tydiqa", split=s).to_list() for s in ("train", "validation")); mcm = ca.jl(ca.REB / "v2/task_cog/tydiqa_qovC/xtreme_cog.jsonl"); why = collections.defaultdict(set); lang = lambda r: r["id"].split("-")[0]
    did, dq, dc = {r["id"] for r in dv}, {norm(r["question"]) for r in dv}, {norm(r["context"]) for r in dv}; ds = {norm(s) for s in ca.sents(r["context"] for r in dv)} | {norm(s) for r in dv if (s := rb.ans_sentence(r))} - {""}
    for i, r in enumerate(tr):
        s = rb.ans_sentence(r)
        for k, c in (("id", r["id"] in did), ("question", norm(r["question"]) in dq), ("passage", norm(r["context"]) in dc), ("answer_sentence", bool(s) and norm(s) in ds)):
            if c: why[i].add(k)
    for i in near_hits([r["question"] for r in tr], [r["question"] for r in dv]): why[i].add("near_question")
    for i in near_hits([r["context"] for r in tr], [r["context"] for r in dv]): why[i].add("passage")
    Et, Ed = emb([r["question"] for r in tr]), emb([r["question"] for r in dv]); at, ad = [ca.ans(r) for r in tr], [ca.ans(r) for r in dv]; nt, nd = [norm(a) for a in at], [norm(a) for a in ad]; ut, ud = [nums(a) for a in at], [nums(a) for a in ad]; Eat, Ead = emb(at), emb(ad); lt, ld = [lang(r) for r in tr], [lang(r) for r in dv]
    for a in range(0, len(tr), 4096):
        S = (Et[a:a + 4096] @ Ed.T).float(); I, J = (S >= T_LOW).nonzero(as_tuple=True); V = S[I, J].tolist(); AV = (Eat[I + a].float() * Ead[J].float()).sum(1).tolist()
        for i, j, v, av in zip((I + a).tolist(), J.tolist(), V, AV):
            if lt[i] == ld[j]:
                if nt[i] and nt[i] == nd[j]: why[i].add("same_answer")
            else:
                if v >= T_X: why[i].add("translated")
                if av >= T_A: why[i].add("translated_answer")
                if ut[i] & ud[j]: why[i].add("translated_number")
    keep = [r for i, r in enumerate(tr) if i not in why]; kid = {r["id"] for r in keep}; mk = [r for r in mcm if r["id"] in kid and norm(r["x"]) not in ds]; C = lambda R: dict(collections.Counter(map(lang, R)).most_common())
    o = dict(threshold_translated=T_X, recall_on_mlqa_twins=calibrate(), train_rows=len(tr), dropped=len(why), kept=len(keep), dropped_by_rule=dict(collections.Counter(k for w in why.values() for k in w).most_common()), english_rows_kept_for_finetuning=[C(keep)["english"], C(tr)["english"]], dropped_pct_by_lang={l: round(100 * (1 - C(keep).get(l, 0) / n), 1) for l, n in C(tr).items()}, mcm_rows=len(mcm), mcm_kept=len(mk), mcm_kept_by_lang=C(mk)); print(json.dumps(o, indent=1), flush=True)
    if dry: return
    dump("tydiqa_goldp_train.clean.jsonl", keep); dump("tydiqa_qovC/xtreme_cog.jsonl".replace("/", "."), mk); dump("tydiqa_removed_train_ids.jsonl", [dict(id=tr[i]["id"], reasons=sorted(w)) for i, w in sorted(why.items())]); REPORT["tydiqa"] = o; REP.write_text(json.dumps(REPORT, indent=1, ensure_ascii=False))
def mlqa(dry):
    """drop v2 MLQA rows with a sentence that is exactly or nearly in an MLQA dev/test or XQuAD passage, or an evaluation question"""
    from datasets import load_dataset
    R = ca.jl(ca.REB / "v2/task_cog/mlqa_pairs_dense_1way/xtreme_cog.jsonl"); ev = set()
    for sp in ("dev", "test"):
        for X in ca.mlqa_all(sp).values(): ev |= {s.strip() for r in X for s in rb.CSENT.split(r["context"]) if len(norm(s)) >= 12} | ca.sents((r["context"] for r in X), n=12) | {r["question"] for r in X}   # both splitters: rows use CSENT, the checker uses ca.sents
    for l in ("en", "de", "es", "vi", "zh"):
        for r in load_dataset("google/xquad", f"xquad.{l}", split="validation"): ev |= {s.strip() for s in rb.CSENT.split(r["context"]) if len(norm(s)) >= 12} | ca.sents([r["context"]], n=12) | {r["question"]}
    N = {norm(s) for s in ev}; ex = {i for i, r in enumerate(R) if norm(r["zh"]) in N or norm(r["x"]) in N}; nr = {i // 2 for i in near_hits([s for r in R for s in (r["zh"], r["x"])], ev)}; bad = ex | nr; keep = [r for i, r in enumerate(R) if i not in bad]
    o = dict(rows=len(R), dropped_exact=len(ex), dropped_near_only=len(nr - ex), kept=len(keep), dropped_by_direction=dict(collections.Counter(f"{R[i]['src']}-{R[i]['lang']}" for i in bad))); print(json.dumps(o), flush=True)
    if dry: return
    dump("mlqa_pairs_dense_1way.xtreme_cog.jsonl", keep); REPORT["mlqa"] = o; REP.write_text(json.dumps(REPORT, indent=1, ensure_ascii=False))
def xnli(dry):
    L = ("zh", "vi", "en", "de", "es", "fr"); d = ca.RAW / "XNLI-MT-1.0/XNLI-MT-1.0/multinli"; rd = lambda l: [x.rstrip("\n").split("\t")[:2] for x in open(d / f"multinli.train.{l}.tsv", encoding="utf-8")][1:]; T = {l: rd(l) for l in L}; N = len(T["en"]); fix = lambda l, s: rb.detok_zh(s.strip()) if l == "zh" else s.strip()
    used = collections.defaultdict(set); utext = {}
    for f in ("vi", "de", "fr"):
        for r in ca.jl(ca.REB / f"sinoxenic/pairs_{f}.jsonl"):
            for l, s in ((r["src"], r["zh"]), (r["lang"], r["x"])): used[l].add(norm(s)); utext[(l, norm(s))] = s
    get = lambda l, i, k: fix(l, T[l][i][k]) if len(T[l][i]) > k else ""; bad = set(); slot = {}
    for i in range(N):
        for k in (0, 1):
            e = norm(get("en", i, k)); slot[i, k] = e
            if any((n := norm(get(l, i, k))) and n in used[l] for l in L): bad.add(e)
    free = [(i, k) for (i, k), e in slot.items() if e and e not in bad]; strict = [(i, k) for i, k in free if slot[i, 1 - k] not in bad]; print(json.dumps(dict(slots=len(slot), sentence_unused=len({slot[s] for s in free}), whole_example_unused=len({slot[s] for s in strict}))), flush=True)
    def cands(S, text):
        o = {}
        for a, x in (("zh", "vi"), ("en", "de")):
            seen, P = set(), []
            for s in S:
                u, v, e = text(a, s), text(x, s), norm(text("en", s))
                if u and v and e and e not in seen: seen.add(e); P.append((u, v, a, x, e))
            R = [(r, p[4]) for p in P if (r := rb.make_row(p[:4]))]; o[x] = R
        return o
    A = cands(strict, lambda l, s: get(l, *s)); dev = ca.jl(ca.RAW / "XNLI-1.0/XNLI-1.0/xnli.dev.jsonl"); by = {(r["language"], r["pairID"], k): r[f"sentence{k}"].strip() for r in dev for k in (1, 2)}; B = cands(sorted({k[1:] for k in by}), lambda l, s: by[(l, *s)])
    print("cognate candidates", {n: {k: len(v) for k, v in X.items()} for n, X in (("A", A), ("B", B))}, flush=True)
    full = {(l, norm(s)): s for l in ("zh", "vi", "en", "de") for r in T[l] for s in (fix(l, q) for q in r) if s}
    def sim_filter(X, ref, batch=400000):
        F = [(k, r, e) for k, v in X.items() for r, e in v]; Q = emb([r["zh"] for _, r, _ in F]), emb([r["x"] for _, r, _ in F]); best = torch.zeros(len(F), device="cuda"); ref = list(ref)
        for i in range(0, len(ref), batch):
            E = emb(ref[i:i + batch])
            for q in Q:
                for a in range(0, len(q), 2048): best[a:a + 2048] = torch.maximum(best[a:a + 2048], (q[a:a + 2048] @ E.T).max(1).values.float())
            del E
        b = best.cpu().numpy(); o = collections.defaultdict(list); [o[k].append((r, e)) for (k, r, e), s in zip(F, b) if s < T_S]; print("after similarity filter", {k: len(v) for k, v in o.items()}, "of", len(F), flush=True); return o
    other = [s for r in ca.jl(ca.REB / "v2/task_cog/tydiqa_qovC/xtreme_cog.jsonl") for s in (r["zh"], r["x"])] + [s for r in ca.jl(ca.REB / "v2/task_cog/mlqa_pairs_dense_1way/xtreme_cog.jsonl") for s in (r["zh"], r["x"])]
    ev = [r[f"sentence{k}"] for s in ("dev", "test") for r in ca.jl(ca.RAW / f"XNLI-1.0/XNLI-1.0/xnli.{s}.jsonl") if r["language"] in L for k in (1, 2)]
    out = {}
    for n, X, ref, cap in (("A", A, list(utext.values()) + other + ev, 2000), ("B", B, list(full.values()) + other, 2000)):
        X = sim_filter(X, ref)
        for k in X: b = {i // 2 for i in near_any([s for r, _ in X[k] for s in (r["zh"], r["x"])], ref)}; X[k] = [v for i, v in enumerate(X[k]) if i not in b]; print("near-duplicates removed", n, k, len(b), flush=True)
        rng = random.Random(42); X = {k: rng.sample(v, len(v)) for k, v in X.items()}; m = min(cap, min(map(len, X.values()))); taken, rows = set(), []
        for k in sorted(X, key=lambda k: len(X[k])):
            c = 0
            for r, e in X[k]:
                if c == m: break
                if e not in taken: taken.add(e); rows.append(r); c += 1
        rng.shuffle(rows); out[n] = rows
    st = lambda R: dict(rows=len(R), by_lang=dict(collections.Counter(r["lang"] for r in R)), mean_chars_x=round(np.mean([len(r["x"]) for r in R]), 1), mean_cognates=round(np.mean([len(r["x_spans"]) for r in R]), 2)); o = dict(original_probe=st(ca.jl(ca.REB / "why_data/mq_xnli_rows.jsonl")), probe_A=st(out["A"]), probe_B=st(out["B"])); print(json.dumps(o, indent=1), flush=True)
    if dry: return
    dump("mq_xnli_heldout_mt.jsonl", out["A"]); dump("mq_xnli_heldout_human.jsonl", out["B"]); REPORT["xnli"] = o; REP.write_text(json.dumps(REPORT, indent=1, ensure_ascii=False))
if __name__ == "__main__":
    G = dict(tydiqa=tydiqa, mlqa=mlqa, xnli=xnli); ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="+", default=list(G), choices=list(G)); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    for g in a.only: G[g](a.dry)
