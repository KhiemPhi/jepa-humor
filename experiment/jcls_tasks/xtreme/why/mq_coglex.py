"""Cognate matchers for test E (MLQA), copied unchanged from build_task_cogpairs.py (the recipe that built the MLQA pretraining rows), so the
test-time 'cognates' are exactly the kind of words the MCM cognate mask hid:
  European (en-de, en-es, de-es): MUSE dictionary pairs, accent-folded, both >= 4 letters, alphabetic, not identical, edit similarity >= 0.6;
    capitalised non-initial words (names) never matched.  zh-vi: runs of >= 2 Han chars whose Sino-Vietnamese readings appear in order.
anchors(question, q_lang, context, c_lang) -> list of [start, end] char spans in the CONTEXT that are cognates of question words."""
import collections, itertools, re, unicodedata
SX = "/tmp/tudao/sinoxenic/raw"; SIM_MIN, LEN_MIN = 0.6, 4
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
    return d
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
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
TONES = {"̀": "2", "́": "1", "̉": "3", "̃": "4", "̣": "5"}
def vkey(s):
    s = unicodedata.normalize("NFD", s.lower()); tone = "".join(TONES[c] for c in s if c in TONES)
    return unicodedata.normalize("NFC", "".join(c for c in s if c not in TONES)) + tone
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
EURO = {p: cognate_dict(p) for p in ("en-de", "en-es", "de-es")}
def _inv(d):
    r = collections.defaultdict(set)
    for a, bs in d.items():
        for b in bs: r[b].add(a)
    return r
DICT = {**EURO, **{f"{p.split('-')[1]}-{p.split('-')[0]}": _inv(d) for p, d in EURO.items()}}
COG_CELLS = [("vi", "zh"), ("zh", "vi"), ("de", "en"), ("en", "de"), ("es", "en"), ("en", "es"), ("es", "de"), ("de", "es")]   # (context, question)
def anchors(q, ql, c, cl):
    if {ql, cl} == {"zh", "vi"}:
        return [[xs, xe] for _, _, xs, xe, _, _ in sino_match(q, c)] if ql == "zh" else [[i, j] for i, j, _, _, _, _ in sino_match(c, q)]
    return [[xs, xe] for _, _, xs, xe, _, _ in euro_match(q, c, DICT[f"{ql}-{cl}"])]
