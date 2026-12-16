"""Build confirm.jsonl: cleaned TyDiQA *train* questions that Experiment 001's frozen corpus never used. The corpus itself is only read.
Kept only if the question, article and passage are absent from pretrain / finetune_en / selection, there is no near-duplicate or translated question
in those files or in TyDiQA dev, and no passage sentence is a pretraining sentence. No model is scored here.
Usage: python -I exp003/build_confirm.py   -> ~/research/datasets/jepa-humor/exp003/confirm.jsonl, exp003/frozen/confirm_report.json"""
import collections, hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[1]; D = Path.home() / "research/datasets/jepa-humor"; OUT = D / "exp003/confirm.jsonl"
if OUT.exists(): sys.exit(f"{OUT} exists; it is frozen.")
s = importlib.util.spec_from_file_location("bc", REPO / "audit/build_clean_sets.py"); bc = importlib.util.module_from_spec(s); s.loader.exec_module(bc); ca = bc.ca; norm = ca.norm
from datasets import load_dataset
T = ca.jl(D / "rebuilt/clean/tydiqa_goldp_train.clean.jsonl"); P, F, S = (ca.jl(D / f"exp001/{n}.jsonl") for n in ("pretrain", "finetune_en", "selection")); V = load_dataset("google/xtreme", "tydiqa", split="validation").to_list()
lang = lambda r: r["id"].split("-")[0]; tid = {r["id"]: r for r in T}; used = [tid[i] for i in {r["id"] for r in P}] + F + S
uq = {norm(r["zh"]) for r in P} | {norm(r["question"]) for r in F + S + V}; ut = {norm(r["title"]) for r in used}; uc = {norm(r["context"]) for r in used + V}; us = {norm(r["x"]) for r in P}; n = {}
C = [r for r in T if norm(r["question"]) not in uq]; n["unused question"] = len(C)
C = [r for r in C if norm(r["title"]) not in ut and norm(r["context"]) not in uc]; n["and unused article and passage"] = len(C)
seen = set(); C = [r for r in C if not (norm(r["question"]) in seen or seen.add(norm(r["question"])))]; n["and unique question"] = len(C)
C = [r for r in C if not any(norm(x) in us for x in ca.sents([r["context"]], n=1) if len(norm(x)) >= 12)]; n["and no pretraining sentence in passage"] = len(C)
ref = sorted({r["zh"] for r in P} | {r["question"] for r in F + S + V}); bad = bc.near_any([r["question"] for r in C], ref); C = [r for i, r in enumerate(C) if i not in bad]; n["and no near-duplicate question"] = len(C)
bad = bc.near_any([r["context"] for r in C], [r["context"] for r in used + V]); C = [r for i, r in enumerate(C) if i not in bad]; n["and no near-duplicate passage"] = len(C)
RL = [(lang(tid[i]), tid[i]["question"]) for i in {r["id"] for r in P}] + [(lang(r), r["question"]) for r in F + S + V]; RL = sorted(set(RL))
def emb(X): return torch.as_tensor(np.asarray(e) if not torch.is_tensor(e := bc.emb(X)) else e).float().cuda()
A, B = emb([r["question"] for r in C]), emb([q for _, q in RL]); A, B = torch.nn.functional.normalize(A, dim=-1), torch.nn.functional.normalize(B, dim=-1); rl = np.array([l for l, _ in RL]); drop = set()
for l in {lang(r) for r in C}:                       # other languages only: same-language lookalikes are handled above
    I = [i for i, r in enumerate(C) if lang(r) == l]; J = torch.as_tensor(np.where(rl != l)[0]).cuda(); m = (A[I] @ B[J].T).max(1).values; drop |= {i for i, v in zip(I, m.tolist()) if v >= .86}
C = [r for i, r in enumerate(C) if i not in drop]; n["and no likely translated question (LaBSE >= .86)"] = len(C); C.sort(key=lambda r: r["id"])
OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in C), encoding="utf-8"); OUT.chmod(0o444)
words = lambda t: set(t.lower().split())
def prof(R): return dict(questions=len(R), articles=len({(lang(r), r["title"]) for r in R}), by_lang=dict(sorted(collections.Counter(map(lang, R)).items())), median_passage_chars=float(np.median([len(r["context"]) for r in R])), median_answer_chars=float(np.median([len(r["answers"]["text"][0]) for r in R])),
                         question_words_found_in_passage=round(float(np.mean([len((q := words(r["question"])) & words(r["context"])) / max(1, len(q)) for r in R])), 3))
o = dict(sha256=hashlib.sha256(OUT.read_bytes()).hexdigest(), remaining_after_each_step=n, confirm=prof(C), selection_without_english=prof([r for r in S if lang(r) != "english"]))
(REPO / "exp003/frozen/confirm_report.json").write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=1))
