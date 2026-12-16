"""Build the Experiment 001 corpus from the decontaminated TyDiQA files. Deterministic (seed 42); refuses to overwrite a frozen corpus.
  pretrain.jsonl   MCM rows (both arms read this same file)      finetune_en.jsonl  English fine-tuning questions
  selection.jsonl  9-language pilot set taken from TRAIN, split by article title. The official TyDiQA dev set is the locked test and is not read here
                   except to prove there is no overlap.
Usage: python -I exp001/build_corpus.py"""
import collections, importlib.util, json, os, random, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]; OUT = Path.home() / "research/datasets/jepa-humor/exp001"
s = importlib.util.spec_from_file_location("ca", REPO / "audit/contamination_audit.py"); ca = importlib.util.module_from_spec(s); s.loader.exec_module(ca); norm = ca.norm
if OUT.exists(): sys.exit(f"{OUT} exists; it is frozen. Remove it on purpose to rebuild.")
C = ca.REB / "clean"; T = ca.jl(C / "tydiqa_goldp_train.clean.jsonl"); M = ca.jl(C / "tydiqa_qovC.xtreme_cog.jsonl"); lang = lambda r: r["id"].split("-")[0]
by = collections.defaultdict(lambda: collections.defaultdict(list)); [by[lang(r)][norm(r["title"])].append(r) for r in T]; held = set()
for l in sorted(by):                       # whole articles until min(300, 10%) questions per language
    ts = sorted(by[l]); random.Random(f"42-{l}").shuffle(ts); want = min(300, sum(map(len, by[l].values())) // 10); n = 0
    for t in ts:
        if n >= want: break
        held.add(t); n += len(by[l][t])
sel = [r for r in T if norm(r["title"]) in held]; sid = {r["id"] for r in sel}; sc = {norm(r["context"]) for r in sel}; sq = {norm(r["question"]) for r in sel}; ss = {norm(x) for x in ca.sents((r["context"] for r in sel), n=1)}
tid = {r["id"]: r for r in T}; ok = lambda r: r["id"] not in sid and norm(r["context"]) not in sc and norm(r["question"]) not in sq
pre = [m for m in M if ok(tid[m["id"]]) and norm(m["x"]) not in ss]
s2 = importlib.util.spec_from_file_location("bc", REPO / "audit/build_clean_sets.py"); bc = importlib.util.module_from_spec(s2); s2.loader.exec_module(bc)
Q = sorted({m["zh"] for m in pre}); bad = {Q[i] for i in bc.near_any(Q, [r["question"] for r in sel])}; pre = [m for m in pre if m["zh"] not in bad]   # questions that are near-duplicates of a selection question
ft = [r for r in T if lang(r) == "english" and ok(r)]
OUT.mkdir(parents=True)
for n, R in (("pretrain", pre), ("finetune_en", ft), ("selection", sel)): (OUT / f"{n}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in R), encoding="utf-8")
from datasets import load_dataset
dv = load_dataset("google/xtreme", "tydiqa", split="validation").to_list(); o = {}
def chk(n, a, b, near=True): r = ca.overlap(a, b, near); o[n] = dict(exact=r["exact"], near=r.get("near_dup"), of=r["unique_B"])
for n, E in (("selection", sel), ("locked test (TyDiQA dev)", dv)):
    chk(f"pretrain questions -> {n} questions", [r["zh"] for r in pre], [r["question"] for r in E]); chk(f"pretrain sentences -> {n} passage sentences", [r["x"] for r in pre], ca.sents(r["context"] for r in E), near=False)
    chk(f"finetune questions -> {n} questions", [r["question"] for r in ft], [r["question"] for r in E]); chk(f"finetune passages -> {n} passages", [r["context"] for r in ft], [r["context"] for r in E])
chk("selection questions -> locked test questions", [r["question"] for r in sel], [r["question"] for r in dv]); chk("selection passages -> locked test passages", [r["context"] for r in sel], [r["context"] for r in dv])
info = dict(rows=dict(pretrain=len(pre), finetune_en=len(ft), selection=len(sel), locked_test=len(dv)), pretrain_by_lang=collections.Counter(r["lang"] for r in pre), selection_by_lang=collections.Counter(map(lang, sel)), overlap=o)
(REPO / "exp001/frozen/corpus_report.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info, indent=1))
