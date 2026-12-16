"""Experiment 001 fine-tuning and scoring: the TyDiQA recipe of xtreme_ft.py on the frozen English file, final model, XTREME scorer.
  python -I exp001/evaluate.py run --encoder DIR|base --out FILE.json --seed 42 [--split selection|test --unlock-test] [--smoke]
  python -I exp001/evaluate.py compare --runs DIR [--split selection|test]        (expects DIR/<arm>/ft/<split>_s<seed>.json)"""
import argparse, json, os, random, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / "experiment/master_xlm/sinoxenic/src")); os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
C = json.load(open(REPO / "exp001/config.json")); F = C["finetune"]; DATA = Path(C["corpus_dir"]).expanduser(); CODE = dict(arabic="ar", bengali="bn", english="en", finnish="fi", indonesian="id", korean="ko", russian="ru", swahili="sw", telugu="te")
p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["run", "compare"]); p.add_argument("--encoder"); p.add_argument("--out"); p.add_argument("--seed", type=int, default=42); p.add_argument("--split", default="selection", choices=["selection", "test"])
p.add_argument("--unlock-test", action="store_true"); p.add_argument("--runs"); p.add_argument("--smoke", action="store_true"); a = p.parse_args()
def missing(runs): return [f"{m}/ft/selection_s{s}.json" for m in ("mlm", "mcm") for s in F["seeds"] if not (Path(runs) / m / f"ft/selection_s{s}.json").exists()]
if a.cmd == "compare":
    R = {m: [json.load(open(Path(a.runs) / m / f"ft/{a.split}_s{s}.json")) for s in F["seeds"]] for m in ("mlm", "mcm")}; v = {m: np.array([r["avg_f1"] for r in x]) for m, x in R.items()}; d = v["mcm"] - v["mlm"]
    for m in v: print(m, "median", round(float(np.median(v[m])), 2), "seeds", v[m].round(2).tolist())
    print("MCM - MLM: median gap", round(float(np.median(v["mcm"]) - np.median(v["mlm"])), 2), "| per-seed", d.round(2).tolist()); [print(f"  {l}: {np.median([r['by_lang'][l]['f1'] for r in R['mcm']]) - np.median([r['by_lang'][l]['f1'] for r in R['mlm']]):+.2f}") for l in CODE.values()]
    print("One pretraining run per arm: fine-tuning seeds do not measure pretraining variance."); sys.exit()
if a.split == "test":
    runs = Path(a.out).resolve().parents[2]; m = missing(runs)
    if not a.unlock_test or m: sys.exit(f"locked test refused: unlock flag={a.unlock_test}, selection results missing={m}")
if Path(a.out).exists(): print("already finished:", a.out); sys.exit(0)
import torch
from datasets import Dataset, load_dataset
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup
from jepa_humor.finetune_xlm import _prepare_train_features, _prepare_val_features, _postprocess, _run_inference, _xtreme_score
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = torch.device("cuda"); t0 = time.time(); ML, ST = F["max_len"], F["stride"]
tok = AutoTokenizer.from_pretrained(C["model"], revision=C["revision"]); rd = lambda n: [json.loads(l) for l in open(DATA / n, encoding="utf-8")]; tr, ev = rd(F["data"]), rd("selection.jsonl") if a.split == "selection" else load_dataset("google/xtreme", "tydiqa", split="validation").to_list()
if a.smoke: tr, ev = tr[:320], [r for l in CODE for r in [x for x in ev if x["id"].startswith(l + "-")][:10]]
tr = Dataset.from_list(tr); f = tr.map(lambda x: _prepare_train_features(x, tok, ML, ST), batched=True, remove_columns=tr.column_names); f.set_format("torch", columns=["input_ids", "attention_mask", "start_positions", "end_positions"])
dl = torch.utils.data.DataLoader(f, batch_size=F["bs"], shuffle=True, generator=torch.Generator().manual_seed(a.seed)); kw = dict(revision=C["revision"]) if a.encoder == "base" else {}
model = AutoModelForQuestionAnswering.from_pretrained(C["model"] if a.encoder == "base" else a.encoder, **kw).to(dev); nd = ("bias", "LayerNorm.weight"); N = list(model.named_parameters())
opt = torch.optim.AdamW([{"params": [q for n, q in N if not any(k in n for k in nd)], "weight_decay": F["wd"]}, {"params": [q for n, q in N if any(k in n for k in nd)], "weight_decay": 0.0}], lr=F["lr"], eps=1e-8)
ep = 1 if a.smoke else F["epochs"]; sch = get_linear_schedule_with_warmup(opt, F["warmup"], ep * len(dl)); model.train()
for e in range(ep):
    for b in dl:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16): loss = model(**{k: v.to(dev) for k, v in b.items()}).loss
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
    print(f"epoch {e} loss {float(loss):.4f} {(time.time() - t0) / 60:.1f} min", flush=True)
model.eval(); train_min = (time.time() - t0) / 60; R = {}; PR = {}
for name, l in CODE.items():
    ex = Dataset.from_list([r for r in ev if r["id"].startswith(name + "-")]); fd = ex.map(lambda x: _prepare_val_features(x, tok, ML, ST), batched=True, remove_columns=ex.column_names).to_dict(); s, e = _run_inference(model, fd, dev, 128, True)
    PR[l] = _postprocess(ex.to_dict(), fd, s, e); em, f1 = _xtreme_score(PR[l], [{"id": x["id"], "answers": x["answers"]} for x in ex], l); R[l] = dict(f1=f1, em=em, n=len(ex)); print(l, R[l], flush=True)
o = dict(encoder=a.encoder, split=a.split, seed=a.seed, smoke=a.smoke, train_steps=ep * len(dl), avg_f1=float(np.mean([r["f1"] for r in R.values()])), avg_em=float(np.mean([r["em"] for r in R.values()])), by_lang=R, train_minutes=train_min, minutes=(time.time() - t0) / 60, vram_gb=torch.cuda.max_memory_reserved() / 2**30)
Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(PR, open(str(a.out).replace(".json", ".preds.json"), "w"), ensure_ascii=False); json.dump(o, open(a.out, "w"), indent=1); print("avg F1", round(o["avg_f1"], 2), f"{o['minutes']:.1f} min", flush=True)
