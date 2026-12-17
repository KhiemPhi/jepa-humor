"""PAN-X H122 (PAWS-X lesson: the target should keep ONLY the task content). From task_cog/panx_E rows (x_spans = spaCy entity words in the English side):
K  = mask every English word unit that is NOT an entity (x_spans <- complement units) -> the masked English target keeps only the entity words.
KR = twin: the same number of English word units chosen uniformly at random (random.Random(42)).
Recoverable: every English word has its translation / the copied or transliterated name in the visible X sentence. Text only, no labels."""
import json, os, random
SRC = "/tmp/tudao/jcls_tasks/task_cog/panx_E/xtreme_cog.jsonl"; OUT = "/tmp/tudao/jcls_tasks/task_cog"
rng = random.Random(42); fo = {}
for k in ("panx_K", "panx_KR"):
    os.makedirs(f"{OUT}/{k}", exist_ok=True); fo[k] = open(f"{OUT}/{k}/xtreme_cog.jsonl", "w")
n, fr = 0, []
for l in open(SRC):
    r = json.loads(l); units = r["x_units"]
    ent = {i for i, (us, ue, _) in enumerate(units) if any(us < e and ue > s for s, e in r["x_spans"])}
    keep = [[us, ue] for i, (us, ue, _) in enumerate(units) if i not in ent]
    rand = sorted(rng.sample([[us, ue] for us, ue, _ in units], len(keep)))
    for k, sp in (("panx_K", keep), ("panx_KR", rand)):
        o = dict(r); o["x_spans"] = sp; fo[k].write(json.dumps(o, ensure_ascii=False) + "\n")
    n += 1; fr.append(len(keep) / max(1, len(units)))
print(n, "rows; masked word frac mean", round(sum(fr) / len(fr), 3))
