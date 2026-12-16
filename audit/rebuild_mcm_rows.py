"""Rebuild the MCM pretraining / held-out row files whose builders (build_task_cogpairs.py, dense_cogpairs, the qovC builder) are NOT in the repo.
Matchers come verbatim from experiment/jcls_tasks/xtreme/why/mq_coglex.py; the TyDiQA recipe from why/build_heldout.py. Anything not documented
there is a stated assumption (see rebuilt/PROVENANCE.json). These are reconstructions, not the original files.
Usage: python audit/rebuild_mcm_rows.py [--only ty2 mlqa2 | ty xnli mlqa heldout lexcheck]   (ty and mlqa are superseded by ty2 and mlqa2)"""
import argparse, collections, glob, json, os, random, re, sys, types
from multiprocessing import Pool
from pathlib import Path
os.environ.setdefault("HF_HOME", str(Path.home() / "research/cache/huggingface"))
REPO = Path(__file__).resolve().parents[1]; WHY = REPO / "experiment/jcls_tasks/xtreme/why"
ROOT = Path(os.environ.get("JEPA_DATA", Path.home() / "research/datasets/jepa-humor")); RAW = ROOT / "raw"; OUT = ROOT / "rebuilt"
PROV = OUT / "PROVENANCE.json"
# repo matcher module with only its raw-data path redirected
cog = types.ModuleType("mq_coglex"); src = (WHY / "mq_coglex.py").read_text()
assert src.count('SX = "/tmp/tudao/sinoxenic/raw"') == 1
exec(compile(src.replace('SX = "/tmp/tudao/sinoxenic/raw"', f'SX = {str(RAW)!r}'), "mq_coglex.py", "exec"), cog.__dict__)
DICT = {**cog.DICT, "es-fr": cog.cognate_dict("es-fr")}
def prov(name, **kw):
    p = json.loads(PROV.read_text()) if PROV.exists() else {}; p[name] = kw; PROV.write_text(json.dumps(p, indent=1, ensure_ascii=False)); print(name, json.dumps(kw, ensure_ascii=False)[:900], flush=True)
def dump(rel, rows):
    p = OUT / rel; p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return str(p)
def load(p): return [json.loads(l) for l in open(p)]
# ---------------------------------------------------------------- TyDiQA (recipe: build_heldout.py, applied to TRAIN)
P = set('!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~') | set("«»“”‘’،؟।–—")
LC = dict(arabic="ar", bengali="bn", finnish="fi", indonesian="id", korean="ko", russian="ru", swahili="sw", telugu="te")
WR = re.compile(r"[^\s\[\](){}.,:;!?\"'«»“”‘’،؟।–—/]+"); SENT = re.compile(r"(?<=[.!?।])\s+")
def low(w): return "".join(c for c in w.lower() if c not in P)
def ans_sentence(r):
    c, a0, pos = r["context"], r["answers"]["answer_start"][0], 0
    for s in SENT.split(c):
        st = c.find(s, pos); pos = st + len(s)
        if st <= a0 < pos: return s
def ty_rows(split, TOP, rng):
    from datasets import load_dataset
    out, skip = [], 0
    for r in load_dataset("google/xtreme", "tydiqa", split=split):
        lg = LC.get(r["id"].split("-")[0])
        if lg is None: continue
        sent = ans_sentence(r)
        if not sent: skip += 1; continue
        q = {low(m.group()) for m in WR.finditer(r["question"])} - {""}
        ws = [(m.start(), m.end(), low(m.group())) for m in WR.finditer(sent)]
        qov = [[s, e] for s, e, w in ws if w in q]; qpos = {}
        for m in WR.finditer(r["question"]): qpos.setdefault(low(m.group()), [m.start(), m.end()])
        cont = [[s, e] for s, e, w in ws if len(w) >= 2 and w not in TOP.get(lg, set())]
        if not qov or not cont: skip += 1; continue
        out.append(dict(lang=lg, id=r["id"], zh=r["question"], x=sent, x_spans=sorted(rng.sample(cont, min(len(qov), len(cont)))), qov_spans=qov,
                        qov_partner=[qpos[w] for s, e, w in ws if w in q], held_x_spans=[], x_units=[[s, e, i] for i, (s, e, _) in enumerate(ws)]))
    return out, skip
def top100():
    from datasets import load_dataset
    f = collections.defaultdict(collections.Counter)
    for r in load_dataset("google/xtreme", "tydiqa", split="train"):
        lg = LC.get(r["id"].split("-")[0]); s = ans_sentence(r) if lg else None
        if s: f[lg].update(low(m.group()) for m in WR.finditer(s))
    return {k: {w for w, _ in c.most_common(100)} for k, c in f.items()}
def ty():
    TOP = top100(); tr, sk = ty_rows("train", TOP, random.Random(42)); p = dump("task_cog/tydiqa_qovC/xtreme_cog.jsonl", tr)
    f2 = collections.defaultdict(collections.Counter)      # build_heldout.py takes TOP from the built file itself
    for r in tr: f2[r["lang"]].update(low(m.group()) for m in WR.finditer(r["x"]))
    dv, dsk = ty_rows("validation", {k: {w for w, _ in c.most_common(100)} for k, c in f2.items()}, random.Random(42)); dump("why_data/ty_dev_rows.jsonl", dv)
    from transformers import AutoTokenizer
    sys.path.insert(0, str(WHY)); import numpy as np; from why_common import overlap_tokens, random_matched_spans
    tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base"); n = c = x = 0
    for i, r in enumerate(tr):
        e = tok(r["zh"], r["x"], truncation=True, max_length=128, return_offsets_mapping=True); o, s = e["offset_mapping"], e.sequence_ids(); n += len(o)
        c += len(overlap_tokens(o, s, r["x_spans"], 1)); x += len(overlap_tokens(o, s, random_matched_spans(r, np.random.default_rng([42, i])), 1))
    prov("tydiqa_qovC", path=p, rows=len(tr), skipped=sk, by_lang=collections.Counter(r["lang"] for r in tr), source="google/xtreme tydiqa TRAIN (GoldP)",
         status="RECONSTRUCTION: recipe documented in build_heldout.py; rng order, stop-word source pass and row order assumed",
         checks={"heldout_rows_expected": 3482, "heldout_rows_got": len(dv), "masked_per_tok_crand_expected": .073, "got_crand": round(c / n, 4), "masked_per_tok_randx_expected": .061, "got_randx": round(x / n, 4)})
# ---------------------------------------------------------------- cognate pair rows
CJK = r"㐀-鿿豈-﫿　-〿＀-￯"
def detok_zh(s): return re.sub(rf"(?<=[{CJK}])\s+|\s+(?=[{CJK}])", "", s)
def word_units(x): return [[m.start(), m.end(), i] for i, m in enumerate(re.finditer(r"[^\W\d_]+", x))]
def make_row(t):
    a, x, la, lx = t
    ms = cog.sino_match(a, x) if lx == "vi" else cog.euro_match(a, x, DICT[f"{la}-{lx}"])
    if not ms: return None
    ms = sorted(ms, key=lambda m: m[2])
    return dict(lang=lx, src=la, zh=a, x=x, x_spans=[[m[2], m[3]] for m in ms], zh_spans=[[m[0], m[1]] for m in ms], held_x_spans=[], held_zh_spans=[],
                x_units=cog.vi_units(x) if lx == "vi" else word_units(x))
def cognate_rows(pairs):
    with Pool(os.cpu_count()) as p: return [r for r in p.imap(make_row, pairs, chunksize=2000) if r]
def xnli():
    d = RAW / "XNLI-MT-1.0/XNLI-MT-1.0/multinli"; rd = lambda l: [x.rstrip("\n").split("\t")[:2] for x in open(d / f"multinli.train.{l}.tsv", encoding="utf-8")][1:]
    T = {l: rd(l) for l in ("zh", "vi", "en", "de", "es", "fr")}; n = {}; R = {}
    for a, x in (("zh", "vi"), ("en", "de"), ("es", "fr")):
        seen, ps = set(), []
        for ra, rx in zip(T[a], T[x]):
            if len(ra) < 2 or len(rx) < 2: continue
            for u, v in zip(ra, rx):
                u, v = (detok_zh(u.strip()) if a == "zh" else u.strip()), v.strip()
                if u and v and (u, v) not in seen: seen.add((u, v)); ps.append((u, v, a, x))
        R[x] = cognate_rows(ps); n[f"{a}-{x}"] = {"unique_pairs": len(ps), "with_cognate": len(R[x])}; print(n, flush=True)
    cap = min(145613, *(len(v) for v in R.values())); rng = random.Random(42); R = {k: rng.sample(v, cap) for k, v in R.items()}
    for k, v in R.items(): dump(f"sinoxenic/pairs_{k}.jsonl", v)
    vd = R["vi"] + R["de"]; rng.shuffle(vd); p = dump("sinoxenic/pairs_vi_de.jsonl", vd); al = vd + R["fr"]; rng.shuffle(al); dump("sinoxenic/pairs_vi_de_fr.jsonl", al)
    prov("xnli_pairs", path=p, rows_per_pair=cap, counts=n, source="XNLI-MT-1.0 multinli.train translations (premises and hypotheses, deduplicated)",
         status="RECONSTRUCTION: source inferred from build_heldout.py ('XNLI cognate rows'); selection down to 145,613 rows/pair is a seeded random sample (original rule unknown); held-out lexicon split not documented, so held_* is empty",
         checks={"note": "145,613 rows/pair is IMPOSED by sampling to the number in REPORT section 14, not independently reproduced"})
def squad_json(p):
    out = {}
    for a in json.load(open(p))["data"]:
        for q in a["paragraphs"]:
            for x in q["qas"]: out[x["id"]] = (x["question"], q["context"])
    return out
def mlqa():
    """ORIGINAL CORPUS UNKNOWN. Substitute built only from machine-translated SQuAD *train* (no MLQA dev/test text)."""
    b = RAW / "mlqa_translate/x/mlqa-translate-train"; S = {l: squad_json(b / f"{l}_squad-translate-train-train-v1.1.json") for l in ("zh", "vi", "de", "es")}
    from datasets import load_dataset
    S["en"] = {r["id"]: (r["question"], r["context"]) for r in load_dataset("rajpurkar/squad", split="train")}
    rows, n = [], {}
    for a, x in (("zh", "vi"), ("en", "de"), ("en", "es"), ("de", "es")):
        ids = sorted(set(S[a]) & set(S[x])); seen, ps = set(), []
        for i in ids:
            u, v = S[a][i][0].strip(), S[x][i][0].strip()
            if u and v and (u, v) not in seen: seen.add((u, v)); ps.append((u, v, a, x))
        r = cognate_rows(ps); rows += r; n[f"{a}-{x}"] = {"shared_ids": len(ids), "unique_question_pairs": len(ps), "with_cognate": len(r)}
    random.Random(42).shuffle(rows); p = dump("task_cog/mlqa_pairs_dense_1way.SUBSTITUTE/xtreme_cog.jsonl", rows)
    prov("mlqa_pairs_dense_1way.SUBSTITUTE", path=p, rows=len(rows), counts=n, source="mlqa-translate-train (MT of SQuAD train) + SQuAD train; question pairs only",
         status="SUBSTITUTE, NOT A RECONSTRUCTION: the original source corpus, density rule and direction rule are not recorded anywhere in the repo")
# ---------------------------------------------------------------- v2: recipes fitted to the counts and mask rates released in commit e0ae6f6
V2 = "v2/task_cog"; XT = RAW / "xtreme_squad_translate_train"
def check_masks(rows, want):
    """masked / all tokens for the targeted and random masks, computed as pretrain_x.py does"""
    sys.path.insert(0, str(WHY)); import numpy as np; from why_common import overlap_tokens, random_matched_spans; from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base"); n = c = x = 0
    for a in range(0, len(rows), 4000):
        R = rows[a:a + 4000]; E = tok([r["zh"] for r in R], [r["x"] for r in R], truncation=True, max_length=128, return_offsets_mapping=True)
        for k, r in enumerate(R):
            o, s = E["offset_mapping"][k], E.encodings[k].sequence_ids; n += len(o); c += len(overlap_tokens(o, s, r["x_spans"], 1)); x += len(overlap_tokens(o, s, random_matched_spans(r, np.random.default_rng([42, a + k])), 1))
    return dict(masked_target=round(c / n, 4), masked_randx=round(x / n, 4), rand15_estimate=round(.15 * (1 - 4 * len(rows) / n), 4), recorded=want)
def ty2():
    """question + EVERY passage sentence sharing a word with it; >= 5 words; masked words <= 30% of the sentence; each sentence used once"""
    from datasets import load_dataset
    TOP = top100(); rng = random.Random(42); out, seen = [], set()
    for r in load_dataset("google/xtreme", "tydiqa", split="train"):
        lg = LC.get(r["id"].split("-")[0])
        if lg is None: continue
        q = {low(m.group()) for m in WR.finditer(r["question"])} - {""}; qpos = {}; gold = ans_sentence(r)
        for m in WR.finditer(r["question"]): qpos.setdefault(low(m.group()), [m.start(), m.end()])
        for x in SENT.split(r["context"]):
            ws = [(m.start(), m.end(), low(m.group())) for m in WR.finditer(x)]; qov = [[s, e] for s, e, w in ws if w in q]; cont = [[s, e] for s, e, w in ws if len(w) >= 2 and w not in TOP.get(lg, set())]
            if len(ws) < 5 or not qov or not cont or len(qov) > .3 * len(ws) or x in seen: continue
            seen.add(x); out.append(dict(lang=lg, id=r["id"], zh=r["question"], x=x, x_spans=sorted(rng.sample(cont, min(len(qov), len(cont)))), qov_spans=qov, qov_partner=[qpos[w] for s, e, w in ws if w in q],
                                        held_x_spans=[], x_units=[[s, e, i] for i, (s, e, _) in enumerate(ws)], has_answer=x == gold))
    p = dump(f"{V2}/tydiqa_qovC/xtreme_cog.jsonl", out)
    prov("v2/tydiqa_qovC", path=p, rows=len(out), by_lang=collections.Counter(r["lang"] for r in out), with_gold_answer=sum(r["has_answer"] for r in out), source="google/xtreme tydiqa TRAIN (GoldP)",
         status="FITTED RECONSTRUCTION: rule chosen to match the recorded step count and mask rates; not the original file", checks=dict(rows_implied_by_steps=[68320, 68351], **check_masks(out, dict(target=.0733, randx=.0614, rand15=.1396))))
CSENT = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])\s*"); MAXTOK = 50
def zh_units(x):
    """one unit per Han character; the third field is the run id, so multi-character spans stay inside one run (non-vi rule in random_matched_spans)"""
    return [[m.start() + k, m.start() + k + 1, j] for j, m in enumerate(re.finditer(r"[\u3400-\u9fff]+", x)) for k in range(len(m.group()))]
def flip(r):
    ps = sorted(zip(r["zh_spans"], r["x_spans"])); a = r["zh"]
    return dict(lang=r["src"], src=r["lang"], zh=r["x"], x=a, x_spans=[p for p, _ in ps], zh_spans=[q for _, q in ps], held_x_spans=[], held_zh_spans=[], x_units=zh_units(a) if r["src"] == "zh" else word_units(a))
def mlqa2():
    """aligned context sentences of SQuAD train and its XTREME translate-train versions, >= 2 cognates, <= 50 tokens a side; en-de/en-es one way, de-es and zh-vi both ways"""
    from datasets import load_dataset; from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base"); S = {l: {q["id"]: p["context"] for a in json.load(open(XT / f"squad.translate.train.en-{l}.json"))["data"] for p in a["paragraphs"] for q in p["qas"]} for l in ("de", "es", "vi", "zh")}
    S["en"] = {r["id"]: r["context"] for r in load_dataset("rajpurkar/squad", split="train")}; sp = lambda c: [s.strip() for s in CSENT.split(c) if s.strip()]; rows, n = [], {}; want = {"en-de": 16508, "en-es": 48574, "de-es": 609, "zh-vi": 38026}
    for pr in want:
        a, x = pr.split("-"); seen, ps = set(), {}
        for i in S[a]:
            if i not in S[x] or (c := (S[a][i], S[x][i])) in seen: continue
            seen.add(c); A, B = sp(c[0]), sp(c[1])
            if len(A) == len(B): ps.update(dict.fromkeys((u, v, a, x) for u, v in zip(A, B)))
        R = [r for r in cognate_rows(list(ps)) if len(r["x_spans"]) >= 2]; T = [tok([r[k] for r in R], add_special_tokens=False)["input_ids"] for k in ("zh", "x")]; R = [r for r, u, v in zip(R, *T) if max(len(u), len(v)) <= MAXTOK]
        n[pr] = dict(rows=len(R), documented=want[pr], diff_pct=round(100 * (len(R) / want[pr] - 1), 1)); rows += R + ([flip(r) for r in R] if pr in ("de-es", "zh-vi") else []); print(pr, n[pr], flush=True)
    random.Random(42).shuffle(rows); p = dump(f"{V2}/mlqa_pairs_dense_1way/xtreme_cog.jsonl", rows)
    prov("v2/mlqa_pairs_dense_1way", path=p, rows=len(rows), documented_rows=142352, per_direction=n, source="SQuAD v1.1 train + XTREME SQuAD translate-train (REPORT section 15.1)",
         status="FITTED RECONSTRUCTION: source, directions and >= 2 cognates are documented; sentence alignment and the 50-token cap are inferred; not the original file", checks=check_masks(rows, dict(target=.0739, randx=.0728)))
def held2():
    """TyDiQA probe as in build_heldout.py, with the common-word list taken from the v2 rows"""
    f = collections.defaultdict(collections.Counter)
    for r in load(OUT / V2 / "tydiqa_qovC/xtreme_cog.jsonl"): f[r["lang"]].update(low(m.group()) for m in WR.finditer(r["x"]))
    dv, sk = ty_rows("validation", {k: {w for w, _ in c.most_common(100)} for k, c in f.items()}, random.Random(42)); p = dump("v2/why_data/ty_dev_rows.jsonl", dv)
    prov("v2/ty_dev_rows", path=p, rows=len(dv), expected=3482, status="RECONSTRUCTION", by_lang=collections.Counter(r["lang"] for r in dv))
def heldout():
    """Same steps as build_heldout.py (mq part)."""
    rows = load(OUT / "sinoxenic/pairs_vi_de.jsonl"); random.Random(42).shuffle(rows); mq = rows[:4000]
    p = dump("why_data/mq_xnli_rows.jsonl", mq); prov("mq_xnli_rows", path=p, rows=len(mq), status="RECONSTRUCTION (derived from xnli_pairs; also present in that file)", by_lang=collections.Counter(r["lang"] for r in mq))
def lexcheck():
    """WHY_EXPERIMENTS.md: es-de 1% ... en-es 42% of MLQA test questions contain a deletable context cognate."""
    res = {}
    for cl, ql in cog.COG_CELLS:
        tot = hit = 0
        for a in json.load(open(RAW / f"MLQA_V1_zip/MLQA_V1/MLQA_V1/test/test-context-{cl}-question-{ql}.json"))["data"]:
            for q in a["paragraphs"]:
                for x in q["qas"]:
                    a0 = x["answers"][0]["answer_start"]; a1 = a0 + len(x["answers"][0]["text"]); tot += 1
                    hit += any(s[1] <= a0 or s[0] >= a1 for s in cog.anchors(x["question"], ql, q["context"], cl))
        res[f"context {cl} / question {ql}"] = dict(questions=tot, pct=round(100 * hit / tot, 1))
    prov("lexicon_check", result=res, expected="range 1-42%: es-de 1%, en-es 42%", status="check only")
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); F = dict(ty2=ty2, mlqa2=mlqa2, held2=held2, ty=ty, lexcheck=lexcheck, mlqa=mlqa, xnli=xnli, heldout=heldout); ap.add_argument("--only", nargs="+", default=['ty2', 'mlqa2', 'held2'], choices=list(F))
    OUT.mkdir(parents=True, exist_ok=True)
    for k in ap.parse_args().only: print("==", k, flush=True); F[k]()
