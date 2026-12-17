"""H74 (2026-12-02) TyDiQA question-overlap mask. Rows from the official translate-train only (task languages, no English rows):
side A (zh) = X question, side B (x) = the X context sentence that holds the answer. Mask = every content word of B that also occurs
in the question (exact, or same 4-char prefix for words >= 5 chars; Korean: same first 2 syllables), minus the 100 most frequent
words of that language. Recoverable from A by copy; the skill (find the question terms in the X passage) is what extractive QA uses,
and the English-only FT never trains it in X. x_units = all words of B (single-unit spans) so randx draws the same count at random."""
import collections, glob, json, os, re, sys, unicodedata
# MODE (H75): ans = answer sentence only (H74); pass = answer sentence +-1 neighbour (<= 700 chars, for --max_len 256);
#             all = every passage sentence with >= 1 overlap word (answer or not), one row each
MODE = sys.argv[1] if len(sys.argv) > 1 else "ans"
RAW = "/tmp/tudao/xtreme_raw/translate_train/TyDiQA-GoldP/translate-train"; OUT = "/tmp/tudao/jcls_tasks/task_cog/tydiqa_qov" + {"ans": "", "pass": "P", "all": "S"}[MODE]
os.makedirs(OUT, exist_ok=True)
SENT = re.compile(r"(?<=[.!?।۔])\s+")
W = re.compile(r"[^\W\d_](?:[\ẁ-ͯऀ-෿ً-ٟ]|[^\x00-\x7f\s\W])*", re.U)
def words(t): return [(m.start(), m.end()) for m in W.finditer(t)]
rows, st = [], collections.Counter()
for f in sorted(glob.glob(f"{RAW}/tydiqa.translate.train.en-*.json")):
    l = f.split(".")[-2].split("-")[1]; items = []
    for a in json.load(open(f))["data"]:
        for p in a["paragraphs"]:
            c = p["context"]; bounds = [0] + [m.end() for m in SENT.finditer(c)] + [len(c)]
            for q in p["qas"]:
                s0 = q["answers"][0]["answer_start"]; k = max(i for i in range(len(bounds) - 1) if bounds[i] <= s0)
                if MODE == "ans": items.append((q["question"].strip(), c[bounds[k]:bounds[k + 1]].strip()))
                elif MODE == "pass":
                    w = c[bounds[max(0, k - 1)]:bounds[min(len(bounds) - 1, k + 2)]].strip()
                    items.append((q["question"].strip(), w if len(w) <= 700 else c[bounds[k]:bounds[k + 1]].strip()))
                else: items += [(q["question"].strip(), c[bounds[i]:bounds[i + 1]].strip()) for i in range(len(bounds) - 1)]
    freq = collections.Counter(t[s:e].lower() for qq, ss in items for t in (qq, ss) for s, e in words(t))
    stop = {w for w, _ in freq.most_common(100)}
    key = (lambda w: w[:2]) if l == "ko" else (lambda w: w[:4] if len(w) >= 5 else w)
    for qq, ss in items:
        if len(ss) < 20 or len(ss) > (700 if MODE == "pass" else 600): continue
        qk = {key(qq[s:e].lower()) for s, e in words(qq) if qq[s:e].lower() not in stop and len(qq[s:e]) >= 2}
        ws = words(ss); sp = [[s, e] for s, e in ws if ss[s:e].lower() not in stop and len(ss[s:e]) >= 2 and key(ss[s:e].lower()) in qk]
        if not sp or len(sp) > 0.5 * len(ws): st["skip"] += 1; continue
        rows.append({"lang": l, "zh": qq, "x": ss, "zh_spans": [], "x_spans": sp, "held_zh_spans": [], "held_x_spans": [],
                     "x_units": [[s, e, i] for i, (s, e) in enumerate(ws)], "pair": f"{l}-{l}", "dir": "q>ctx"})
        st[l] += 1; st["masked"] += len(sp); st["words"] += len(ws)
json.dump({"rows": len(rows), "per_lang": {k: v for k, v in st.items() if len(k) == 2}, "masked_per_row": round(st["masked"] / len(rows), 2),
           "word_frac": round(st["masked"] / st["words"], 3), "skipped": st["skip"]}, open(f"{OUT}/stats.json", "w"))
with open(f"{OUT}/xtreme_cog.jsonl", "w") as fo:
    for r in rows: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
print(open(f"{OUT}/stats.json").read())
for r in rows[::4000][:6]: print(r["lang"], "| Q:", r["zh"][:90], "| S:", r["x"][:120], "| M:", [r["x"][s:e] for s, e in r["x_spans"]])
