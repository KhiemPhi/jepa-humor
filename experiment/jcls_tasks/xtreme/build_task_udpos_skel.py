"""UD-POS H100 (2026-12-03) large structural masks on the udpos_C rows (same X>en rows; X visible, English masked). spaCy en_core_web_lg UPOS.
  udS  skeleton: mask EVERY content word (NOUN PROPN VERB ADJ ADV NUM) -> target = the sentence's grammatical frame ("the [M] [M] to [M] .")
  udFn function: mask EVERY function word (ADP DET PRON AUX CCONJ SCONJ PART) -> target = bag of content words without the frame
  udSR / udFnR: random twins built as data (run with --mask cogx like the masks): the same number of words per row, drawn uniformly
        from ALL non-punctuation words of the row (may overlap the mask). --mask randx is not usable at this size: it only picks words
        the mask leaves visible, so its twin of udS would be ~ the function-word mask.
Rows need >= 1 masked word and >= 1 visible non-punct word. All randomness seed 42. Also writes upos.jsonl (per-row UPOS of each unit) for the gate.
Output: /tmp/tudao/jcls_tasks/task_cog/udpos_{S,SR,Fn,FnR}/xtreme_cog.jsonl"""
import json, os, random
import spacy
SRC = "/tmp/tudao/jcls_tasks/task_cog/udpos_C/xtreme_cog.jsonl"
CONT = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"}
FUNC = {"ADP", "DET", "PRON", "AUX", "CCONJ", "SCONJ", "PART"}
rows = [json.loads(l) for l in open(SRC)]
nlp = spacy.load("en_core_web_lg", disable=["parser", "ner", "lemmatizer"])
utag = []
for r, doc in zip(rows, nlp.pipe((r["x"] for r in rows), batch_size=512, n_process=8)):
    starts = {t.idx: t.pos_ for t in doc}
    utag.append([starts.get(u[0]) for u in r["x_units"]])
rng = random.Random(42)
out = {m: [] for m in ("S", "SR", "Fn", "FnR")}
with open("/tmp/tudao/jcls_tasks/task_cog/udpos_upos.jsonl", "w") as f:
    for r, ut in zip(rows, utag):
        f.write(json.dumps(ut) + "\n")
        words = [u for u, p in zip(r["x_units"], ut) if p not in ("PUNCT", "SYM", "SPACE", None)]
        for m, tagset in (("S", CONT), ("Fn", FUNC)):
            pick = [u for u, p in zip(r["x_units"], ut) if p in tagset]
            if not pick or len(pick) >= len(words): continue
            rnd = sorted(rng.sample(words, len(pick)))
            for mm, sp in ((m, pick), (m + "R", rnd)):
                o = dict(r); o["x_spans"] = [[u[0], u[1]] for u in sp]; o["zh_spans"] = []; out[mm].append(o)
for m, R in out.items():
    d = f"/tmp/tudao/jcls_tasks/task_cog/udpos_{m}"; os.makedirs(d, exist_ok=True)
    with open(f"{d}/xtreme_cog.jsonl", "w") as f:
        for o in R: f.write(json.dumps(o, ensure_ascii=False) + "\n")
    nw = sum(len(o["x_units"]) for o in R)
    print(m, len(R), "rows, masked words/row", round(sum(len(o["x_spans"]) for o in R) / len(R), 2), "frac of words", round(sum(len(o["x_spans"]) for o in R) / nw, 3))
