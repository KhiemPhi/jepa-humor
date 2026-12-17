"""PAN-X H95 (2026-12-02) pretrain rows. Source: OPUS-100 X>en rows of xtreme_x2en (zh = X sentence, visible; x = English sentence, masked).
Task languages only: all 36 OPUS languages are PAN-X languages. All OPUS rows (<= 20k per language; only ~25% contain an entity).
Mask "E" (entity): spaCy en_core_web_lg NER on the English side; mask every word inside a PERSON / ORG / GPE / LOC / FAC entity
(PAN-X tags PER / ORG / LOC). Names are copied or transliterated in the X sentence -> recoverable from the visible side; finding the
entity span and type across languages is the NER skill. Rows without such an entity are dropped.
JEPA rand twin = --mask randx on these rows (word-count matched).
Output: /tmp/tudao/jcls_tasks/task_cog/panx_E/xtreme_cog.jsonl"""
import collections, json, os, random
import spacy
SRC = "/tmp/tudao/jcls_tasks/xtreme_x2en/xtreme_cog.jsonl"
CAP = 20000   # all OPUS rows (only ~25% have an entity; 6k/lang gave just 52.7k rows)
ENT = {"PERSON", "ORG", "GPE", "LOC", "FAC"}
rng = random.Random(42)
by = collections.defaultdict(list)
for l in open(SRC):
    r = json.loads(l); by[r["dir"].split(">")[0]].append(r)
rows = []
for k in sorted(by):
    rows += rng.sample(by[k], min(CAP, len(by[k])))
rng.shuffle(rows)
print("langs", len(by), "rows", len(rows))
nlp = spacy.load("en_core_web_lg", disable=["parser", "lemmatizer"])
out = []; types = collections.Counter(); per = collections.Counter()
for r, doc in zip(rows, nlp.pipe((r["x"] for r in rows), batch_size=512, n_process=16)):
    ents = [(e.start_char, e.end_char, e.label_) for e in doc.ents if e.label_ in ENT]
    pick = [u for u in r["x_units"] if any(s <= u[0] and u[1] <= e for s, e, _ in ents)]
    if not pick: continue
    for _, _, t in ents: types[t] += 1
    o = dict(r); o["x_spans"] = [[u[0], u[1]] for u in pick]; o["zh_spans"] = []; o["lang"] = r["dir"].split(">")[0]; out.append(o)
    per[o["lang"]] += 1
d = "/tmp/tudao/jcls_tasks/task_cog/panx_E"; os.makedirs(d, exist_ok=True)
with open(f"{d}/xtreme_cog.jsonl", "w") as f:
    for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
print("rows", len(out), "words/row", round(sum(len(o["x_spans"]) for o in out) / len(out), 2), dict(types), dict(sorted(per.items())))
for o in out[:6]: print(o["lang"], o["x"], [o["x"][s:e] for s, e in o["x_spans"]])
