"""2026-11-29 (user): MLQA pretraining on cognate-rich language pairs ONLY -- en-de, en-es, de-es, vi-zh -- "using the same recipe the
original MLQA have", from the SQuAD translations (user choice), and "it goes both way: each pair have 2 version" (8 directions).
Recipe copied from the original multi-pair MLQA run (sinoxenic build_data_multi.py + build_data.py):
  * European cognates = MUSE ground-truth dictionary pairs (en-de, en-es, de-es) with similar spelling: accent-folded lowercase,
    both >= 4 letters, alphabetic, not identical, normalised edit similarity >= 0.6; capitalised non-initial A words (names)
    never matched; an A word is matched one-to-one to an occurrence of one of its B translations (whole words).
  * vi-zh cognates = runs of >= 2 Han chars whose Sino-Vietnamese (Unihan kVietnamese, trad/simp variants) readings appear in order
    as consecutive vi syllables (greedy longest-first, maxn 4). SQuAD zh is not word-segmented -> no zh word bounds (XNLI had them).
  * 20% of cognate word types (md5 of the A / zh word) held out: never masked (held_* spans).
  * a row is kept only with >= 1 train cognate; each pair capped at the zh-vi row count (original recipe: CAP = len(zh-vi rows)).
  * NEW (user): both directions per pair -- A visible / B cognates masked, and B visible / A cognates masked (same matches).
Sentences: SQuAD v1.1 train (English) + XTREME SQuAD translate-train de/es/vi/zh, aligned by question id; questions always,
context sentences when both sides split into the same number of sentences. de-es / vi-zh = two translations of the same item.
Rows deduped vs every XTREME eval set (evalhash). Output: /tmp/tudao/jcls_tasks/task_cog/mlqa_pairs/{xtreme_cog.jsonl, stats.json}."""
import collections, glob, hashlib, itertools, json, os, random, re, sys, unicodedata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalhash
RAW = "/tmp/tudao/xtreme_raw/translate_train/SQuAD/translate-train"; SX = "/tmp/tudao/sinoxenic/raw"
OUT = "/tmp/tudao/jcls_tasks/task_cog/mlqa_pairs"; os.makedirs(OUT, exist_ok=True)
SIM_MIN, LEN_MIN = 0.6, 4
random.seed(42); EVAL = evalhash.build()
# ---------------- parallel sentences from SQuAD (en original + translations)
from datasets import load_dataset
SENT = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")
def nfc(s): return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s.strip()))
def sents(s): return [nfc(x) for x in SENT.split(s) if x.strip()]
EN = {r["id"]: r for r in load_dataset("rajpurkar/squad", split="train")}
TR = {}   # lang -> qid -> (question, context)
for l in ("de", "es", "vi", "zh"):
    m = {}
    for a in json.load(open(f"{RAW}/squad.translate.train.en-{l}.json"))["data"]:
        for p in a["paragraphs"]:
            for q in p["qas"]: m[q["id"]] = (q["question"], p["context"])
    TR[l] = m; print("squad", l, len(m), flush=True)
def item(l, qid):
    if l == "en": e = EN.get(qid); return (e["question"], e["context"]) if e else None
    return TR[l].get(qid)
def parallel(a, b):
    out, seen_ctx, seen = [], set(), set()
    for qid in sorted(set(TR.get(a, EN)) & set(TR.get(b, EN)) & set(EN)):
        ia, ib = item(a, qid), item(b, qid)
        cand = [(nfc(ia[0]), nfc(ib[0]))]
        ck = EN[qid]["context"]
        if ck not in seen_ctx:
            seen_ctx.add(ck); sa, sb = sents(ia[1]), sents(ib[1])
            if len(sa) == len(sb): cand += list(zip(sa, sb))
        for x, y in cand:
            if x and y and len(x) <= 300 and len(y) <= 300 and (x, y) not in seen: seen.add((x, y)); out.append((x, y))
    random.shuffle(out); return out
# ---------------- European cognates (build_data_multi.py)
def fold(w):
    w = unicodedata.normalize("NFD", w.lower()); return "".join(c for c in w if not unicodedata.combining(c)).replace("ß", "ss")
def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
def cognate_dict(pair):
    d = collections.defaultdict(set)
    for line in open(f"{SX}/muse/{pair}.txt", encoding="utf-8"):
        p = line.split()
        if len(p) != 2: continue
        a, b = p[0].lower(), p[1].lower(); fa, fb = fold(a), fold(b)
        if len(fa) < LEN_MIN or len(fb) < LEN_MIN or not fa.isalpha() or not fb.isalpha() or fa == fb: continue
        if 1 - lev(fa, fb) / max(len(fa), len(fb)) >= SIM_MIN: d[a].add(b)
    print(f"{pair}: {len(d)} A words with a cognate translation", flush=True); return d
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
def heldout(w): return int(hashlib.md5(w.encode()).hexdigest(), 16) % 5 == 0
def euro_match(a, x, D):
    aw = [(m.start(), m.end(), m.group().lower()) for k, m in enumerate(WORD.finditer(a)) if k == 0 or not m.group()[0].isupper()]
    xw = [(m.start(), m.end(), m.group().lower()) for m in WORD.finditer(x)]
    pos = collections.defaultdict(list)
    for k, (_, _, w) in enumerate(xw): pos[w].append(k)
    used, ms = set(), []
    for s, e, w in aw:
        for t in sorted(D.get(w, ())):
            k = next((k for k in pos.get(t, []) if k not in used), None)
            if k is not None: used.add(k); ms.append((s, e, xw[k][0], xw[k][1], w, t)); break
    return ms
def word_units(s): return [[m.start(), m.end(), k] for k, m in enumerate(WORD.finditer(s))]
# ---------------- Sino-Vietnamese cognates (build_data.py)
TONES = {"̀": "2", "́": "1", "̉": "3", "̃": "4", "̣": "5"}
def vkey(s):
    s = unicodedata.normalize("NFD", s.lower()); tone = "".join(TONES[c] for c in s if c in TONES)
    return unicodedata.normalize("NFC", "".join(c for c in s if c not in TONES)) + tone
HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
VI = collections.defaultdict(set)
for line in open(f"{SX}/Unihan/Unihan_Readings.txt", encoding="utf-8"):
    if line.startswith("#") or not line.strip(): continue
    cp, field, val = line.rstrip("\n").split("\t")
    if field == "kVietnamese": VI[chr(int(cp[2:], 16))] |= {vkey(r) for r in val.split()}
var = collections.defaultdict(set)
for line in open(f"{SX}/Unihan/Unihan_Variants.txt", encoding="utf-8"):
    if line.startswith("#") or not line.strip(): continue
    cp, field, val = line.rstrip("\n").split("\t")
    if field in ("kTraditionalVariant", "kSimplifiedVariant"):
        a_ = chr(int(cp[2:], 16))
        for v in val.split(): b_ = chr(int(v.split("<")[0][2:], 16)); var[a_].add(b_); var[b_].add(a_)
for a_, bs in list(var.items()):
    for b_ in bs: VI[a_] |= VI.get(b_, set())
VI = {k: v for k, v in VI.items() if v}
VI_SYL = re.compile(r"[^\W\d_]+", re.UNICODE)
def vi_units(x): return [[m.start(), m.end(), i] for i, m in enumerate(VI_SYL.finditer(x))]
def zh_units(s): return [[k, k + 1, j] for j, m in enumerate(re.finditer(r"[㐀-䶿一-鿿豈-﫿]+", s)) for k in range(m.start(), m.end())]
def sino_match(zh, x, maxn=4, cap=64):
    units = vi_units(x); keys = [vkey(x[s:e]) for s, e, _ in units]; idx = collections.defaultdict(list)
    for n in range(2, maxn + 1):
        for i in range(len(units) - n + 1): idx[tuple(keys[i:i + n])].append(i)
    used, out, i = set(), [], 0
    while i < len(zh):
        hit = None
        for n in range(maxn, 1, -1):
            seg = zh[i:i + n]
            if len(seg) < n or not all(c in VI for c in seg): continue
            for cand in itertools.islice(itertools.product(*[sorted(VI[c]) for c in seg]), cap):
                for u in idx.get(tuple(cand), []):
                    if not any(u + k in used for k in range(n)): hit = (n, u); break
                if hit: break
            if hit: break
        if hit:
            n, u = hit; used.update(range(u, u + n)); xs, xe = units[u][0], units[u + n - 1][1]
            out.append((i, i + n, xs, xe, zh[i:i + n], x[xs:xe].lower())); i += n
        else: i += 1
    return out
# ---------------- build both directions
def rows_for(pair):
    a, b = pair.split("-"); P = parallel(a, b); fwd, rev = [], []; n_eval = 0; wc = collections.Counter()
    D = None if pair == "zh-vi" else cognate_dict(pair)
    for x, y in P:   # x = a text, y = b text
        if evalhash.h(x) in EVAL or evalhash.h(y) in EVAL: n_eval += 1; continue
        ms = sino_match(x, y) if D is None else euro_match(x, y, D)
        tr = [m for m in ms if not heldout(m[4])]
        if not tr: continue
        for m in tr: wc[(m[4], m[5])] += 1
        ua, ub = (zh_units(x), vi_units(y)) if D is None else (word_units(x), word_units(y))
        hd = [m for m in ms if heldout(m[4])]
        fwd.append({"lang": b, "zh": x, "x": y, "zh_spans": [[m[0], m[1]] for m in tr], "x_spans": [[m[2], m[3]] for m in tr],
                    "words": [f"{m[4]}|{m[5]}" for m in tr], "held_zh_spans": [[m[0], m[1]] for m in hd], "held_x_spans": [[m[2], m[3]] for m in hd],
                    "x_units": ub, "pair": pair, "dir": f"{a}>{b}"})
        rev.append({"lang": a, "zh": y, "x": x, "zh_spans": [[m[2], m[3]] for m in tr], "x_spans": [[m[0], m[1]] for m in tr],
                    "words": [f"{m[5]}|{m[4]}" for m in tr], "held_zh_spans": [[m[2], m[3]] for m in hd], "held_x_spans": [[m[0], m[1]] for m in hd],
                    "x_units": ua, "pair": pair, "dir": f"{b}>{a}"})
    nm = sum(len(r["words"]) for r in fwd)
    st = {"parallel": len(P), "eval_dropped": n_eval, "kept_per_dir": len(fwd), "cognates_per_row": round(nm / max(1, len(fwd)), 2),
          "keep_rate": round(len(fwd) / max(1, len(P) - n_eval), 3), "top": [f"{p}|{q}" for (p, q), _ in wc.most_common(12)]}
    print(pair, json.dumps(st, ensure_ascii=False), flush=True); return fwd, rev, st
R, stats = {}, {}
for pair in ("en-de", "en-es", "de-es", "zh-vi"):
    f, r, stats[pair] = rows_for(pair); R[pair] = (f, r)
CAP = len(R["zh-vi"][0]); stats["_cap_per_dir"] = CAP   # original recipe: CAP = number of zh-vi rows; other pairs truncated to it (de-es has fewer)
rows = []
for pair, (f, r) in R.items():
    keep = random.sample(range(len(f)), min(CAP, len(f))); rows += [f[i] for i in keep] + [r[i] for i in keep]
random.shuffle(rows)
with open(f"{OUT}/xtreme_cog.jsonl", "w") as fo:
    for r in rows: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
stats["_rows"] = len(rows); stats["_by_dir"] = collections.Counter(r["dir"] for r in rows)
json.dump(stats, open(f"{OUT}/stats.json", "w"), indent=1, ensure_ascii=False); print("BUILD DONE", len(rows), flush=True)
