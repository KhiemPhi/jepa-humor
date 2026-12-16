"""XTREME zero-shot fine-tune + eval, official google-research/xtreme recipes (scripts/train_*.sh, checked 2026-11-27):
  xnli   : MNLI train (en), lr 2e-5, 5 ep, bs 32, len 128, no warmup, wd 0     -> XNLI test 15 langs (acc)
  pawsx  : PAWS-X en train, lr 2e-5, 5 ep, bs 32, len 128                      -> PAWS-X test 7 langs (acc)
  udpos  : UD English train, lr 2e-5, 10 ep, bs 32, len 128                    -> UD test, every HF udpos config (seqeval F1)
  panx   : PAN-X en train, lr 2e-5, 10 ep, bs 32, len 128                      -> PAN-X test 40 langs (seqeval F1)
  squad  : SQuAD v1.1, lr 3e-5, 3 ep, bs 32, len 384, stride 128, warmup 500, wd 1e-4 -> XQuAD 11 + MLQA 7 (lang=lang) F1/EM
  tydiqa : TyDiQA-GoldP English train, same QA recipe                          -> TyDiQA-GoldP dev 9 langs F1/EM
Model selection (cls/tag tasks, as XTREME's --eval_all_checkpoints/--save_only_best_checkpoint): English dev every EVAL_EVERY steps,
best state kept; QA = final model (XTREME QA scripts do no selection). Deviation: selection interval (XTREME: every 100/1000 steps).
Long tag sentences are split into word chunks of <= 126 subwords (as XTREME's preprocess), first-subword labels.
QA scoring = MLQA/XTREME language-aware scorer (jepa_humor.finetune_xlm._xtreme_score)."""
import argparse, copy, json, os, random, sys, time
import numpy as np, torch
from torch import amp
from datasets import load_dataset, Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, AutoModelForTokenClassification,
                          AutoModelForQuestionAnswering, get_linear_schedule_with_warmup)
X = "google/xtreme"
p = argparse.ArgumentParser()
p.add_argument("--task", required=True, choices=["xnli", "pawsx", "udpos", "panx", "squad", "tydiqa"])
p.add_argument("--model", required=True); p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=42); p.add_argument("--n_train", type=int, default=0)   # smoke tests only
p.add_argument("--max_eval", type=int, default=0)   # smoke tests only
p.add_argument("--stop_after", type=int, default=0)   # 2026-12-01 gated SCREEN only: stop training after N steps (schedule unchanged = identical to a full run up to N), then test the best-so-far state; 0 = unchanged
p.add_argument("--save_model", default="")   # 2026-12-01 gated DIAG only: save the best-dev fine-tuned model here (xnli/pawsx); "" = unchanged
p.add_argument("--track_val", type=int, default=0)   # 2026-12-05 gated DIAG only (PAN-X H144): at every English-dev eval also score the first N validation sentences of every other language (res["track"]); training/selection unchanged; 0 = unchanged
p.add_argument("--save_preds", default="")   # 2026-12-10 gated DIAG (TyDiQA qov mechanism): QA tasks write per-question predictions here as JSON; "" = unchanged
a = p.parse_args()
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
dev = torch.device("cuda")
tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base")
HP = {"xnli": (2e-5, 5, 128, 0, 0.0), "pawsx": (2e-5, 5, 128, 0, 0.0), "udpos": (2e-5, 10, 128, 0, 0.0),
      "panx": (2e-5, 10, 128, 0, 0.0), "squad": (3e-5, 3, 384, 500, 1e-4), "tydiqa": (3e-5, 3, 384, 500, 1e-4)}
LR, EP, ML, WARM, WD = HP[a.task]; BS = 32
EVAL_EVERY = {"xnli": 2000, "pawsx": 500, "udpos": 1000, "panx": 1000}.get(a.task, 0)
t0 = time.time()
def lim(d): return d.select(range(min(a.max_eval, len(d)))) if a.max_eval else d

def train(model, dl, dev_fn=None):
    opt = torch.optim.AdamW([{"params": [p_ for n, p_ in model.named_parameters() if not any(k in n for k in ("bias", "LayerNorm.weight"))], "weight_decay": WD},
                             {"params": [p_ for n, p_ in model.named_parameters() if any(k in n for k in ("bias", "LayerNorm.weight"))], "weight_decay": 0.0}],
                            lr=LR, eps=1e-8)
    steps = EP * len(dl); sch = get_linear_schedule_with_warmup(opt, WARM, steps)
    best, best_state, step, hist = -1.0, None, 0, []
    model.train()
    for ep in range(EP):
        for b in dl:
            b = {k: v.to(dev) for k, v in b.items()}
            with amp.autocast("cuda", dtype=torch.bfloat16): loss = model(**b).loss
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); step += 1
            if dev_fn and (step % EVAL_EVERY == 0 or step == steps):
                s = dev_fn(); hist.append((step, s)); model.train()
                if s > best: best, best_state = s, {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                print(f"step {step}/{steps} loss {float(loss):.4f} en-dev {s:.2f} best {best:.2f} {(time.time()-t0)/60:.1f} min", flush=True)
            if a.stop_after and step >= a.stop_after: break
        if a.stop_after and step >= a.stop_after: break
        print(f"epoch {ep} done {(time.time()-t0)/60:.1f} min", flush=True)
    if best_state is not None: model.load_state_dict(best_state)
    model.eval()
    return {"best_dev": best, "dev_hist": hist, "steps": steps}

def loader(feats, cols):
    feats.set_format("torch", columns=cols)
    return torch.utils.data.DataLoader(feats, batch_size=BS, shuffle=True, generator=torch.Generator().manual_seed(a.seed))

res = {"args": vars(a), "recipe": {"lr": LR, "epochs": EP, "max_len": ML, "warmup": WARM, "wd": WD, "bs": BS, "eval_every": EVAL_EVERY}}

# ---------------- sentence-pair classification
if a.task in ("xnli", "pawsx"):
    if a.task == "xnli":
        tr = load_dataset("nyu-mll/multi_nli", split="train").filter(lambda r: r["label"] in (0, 1, 2)).rename_columns({"premise": "s1", "hypothesis": "s2"})
        dv = load_dataset("facebook/xnli", "en", split="validation").rename_columns({"premise": "s1", "hypothesis": "s2"})
        LANGS = "ar bg de el en es fr hi ru sw th tr ur vi zh".split()
        test = {l: load_dataset("facebook/xnli", l, split="test").rename_columns({"premise": "s1", "hypothesis": "s2"}) for l in LANGS}
        NL = 3
    else:
        tr = load_dataset(X, "PAWS-X.en", split="train").rename_columns({"sentence1": "s1", "sentence2": "s2"})
        dv = load_dataset(X, "PAWS-X.en", split="validation").rename_columns({"sentence1": "s1", "sentence2": "s2"})
        LANGS = "de en es fr ja ko zh".split()
        test = {l: load_dataset(X, f"PAWS-X.{l}", split="test").rename_columns({"sentence1": "s1", "sentence2": "s2"}) for l in LANGS}
        NL = 2
        toint = lambda d: d.map(lambda x: {"label": [int(v) for v in x["label"]]}, batched=True)   # google/xtreme PAWS-X labels are strings
        tr, dv, test = toint(tr), toint(dv), {l: toint(v) for l, v in test.items()}
    if a.n_train: tr = tr.shuffle(seed=0).select(range(a.n_train))
    enc = lambda d: d.map(lambda x: tok(x["s1"], x["s2"], truncation=True, max_length=ML), batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=NL).to(dev)
    def acc(d):
        e = enc(lim(d)); corr = 0
        for i in range(0, len(e), 256):
            ch = e[i:i + 256]; L = max(len(x) for x in ch["input_ids"])
            ids = torch.full((len(ch["input_ids"]), L), tok.pad_token_id); att = torch.zeros_like(ids)
            for j, x in enumerate(ch["input_ids"]): ids[j, :len(x)] = torch.tensor(x); att[j, :len(x)] = 1
            with torch.no_grad(), amp.autocast("cuda", dtype=torch.bfloat16):
                pr = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.argmax(-1).cpu()
            corr += int((pr == torch.tensor(ch["label"])).sum())
        model.train(False); return 100.0 * corr / len(e)
    trf = enc(tr).rename_column("label", "labels")
    from transformers import DataCollatorWithPadding
    trf = trf.remove_columns([c for c in trf.column_names if c not in ("input_ids", "attention_mask", "labels")])
    dl = torch.utils.data.DataLoader(trf, batch_size=BS, shuffle=True, collate_fn=DataCollatorWithPadding(tok), generator=torch.Generator().manual_seed(a.seed))
    dev_fn = lambda: acc(dv)
    if a.track_val and a.task == "xnli":   # 2026-12-05 gated DIAG (XNLI H151 washout check): at every en-dev eval also score the first N validation pairs of
        # every other language (res["track"]); eval-only (no dropout/RNG use), so training and selection are identical to a normal run; 0 = unchanged
        TV = {l: load_dataset("facebook/xnli", l, split="validation").rename_columns({"premise": "s1", "hypothesis": "s2"}) for l in LANGS if l != "en"}
        TV = {l: d.select(range(min(a.track_val, len(d)))) for l, d in TV.items()}; res["track"] = []
        def dev_fn():
            s = acc(dv); t = {l: acc(d) for l, d in TV.items()}; res["track"].append({"en_dev": s, **t})
            print("TRACK " + json.dumps({"en_dev": round(s, 2), "x_mean": round(sum(t.values()) / len(t), 2), **{l: round(v, 2) for l, v in t.items()}}), flush=True); return s
    res["train"] = train(model, dl, dev_fn)
    res["test"] = {l: acc(test[l]) for l in LANGS}
    if a.save_model: model.save_pretrained(a.save_model)

# ---------------- structured prediction
elif a.task in ("udpos", "panx"):
    from datasets import get_dataset_config_names
    key = "pos_tags" if a.task == "udpos" else "ner_tags"
    cfg_en = "udpos.English" if a.task == "udpos" else "PAN-X.en"
    tr = load_dataset(X, cfg_en, split="train"); dv = load_dataset(X, cfg_en, split="validation")
    NAMES = tr.features[key].feature.names
    X40 = "af ar bg bn de el en es et eu fa fi fr he hi hu id it ja jv ka kk ko ml mr ms my nl pt ru sw ta te th tl tr ur vi yo zh".split()
    cfgs = (sorted(c for c in os.listdir(f"{os.environ['HF_HOME']}/datasets/google___xtreme") if c.startswith("udpos."))   # offline: the 33 cached UD configs
            if a.task == "udpos" else [f"PAN-X.{l}" for l in X40])
    if a.task == "udpos": assert len(cfgs) == 33, cfgs
    if a.n_train: tr = tr.shuffle(seed=0).select(range(a.n_train))
    def chunks(tokens, tags):   # split into word chunks of <= ML-2 subwords
        out, cur, ct, n = [], [], [], 0
        for w, t in zip(tokens, tags):
            k = max(1, len(tok.tokenize(w)))
            if cur and n + k > ML - 2: out.append((cur, ct)); cur, ct, n = [], [], 0
            cur.append(w); ct.append(t); n += k
        if cur: out.append((cur, ct))
        return out
    def feats(d):
        rows = []
        for si, r in enumerate(d):
            for ws, ts in chunks(r["tokens"], r[key]):
                e = tok(ws, is_split_into_words=True, truncation=True, max_length=ML)
                lab, prev = [], None
                for wid in e.word_ids():
                    lab.append(-100 if wid is None or wid == prev else ts[wid]); prev = wid
                rows.append({"input_ids": e["input_ids"], "labels": lab, "sid": si})
        return rows
    model = AutoModelForTokenClassification.from_pretrained(a.model, num_labels=len(NAMES)).to(dev)
    def ents(seq):   # port of seqeval 0.0.x get_entities / f1_score (default, non-strict), as XTREME's run_tag.py
        def end_of(pt, t, pty, ty):
            return (pt in "ES") or (pt == "B" and t in "BSO") or (pt == "I" and t in "BSO") or (pt not in "O." and pty != ty)
        def start_of(pt, t, pty, ty):
            return (t in "BS") or (pt in "ES" and t in "EI") or (pt == "O" and t in "EI") or (t not in "O." and pty != ty)
        out, pt, pty, b = set(), "O", "", 0
        for i, c in enumerate(seq + ["O"]):
            t, ty = c[0], c.split("-")[-1]
            if end_of(pt, t, pty, ty): out.add((pty, b, i - 1))
            if start_of(pt, t, pty, ty): b = i
            pt, pty = t, ty
        return out
    def f1(d):
        d = lim(d); rows = feats(d); pred = {}
        model.eval()
        for i in range(0, len(rows), 128):
            ch = rows[i:i + 128]; L = max(len(r["input_ids"]) for r in ch)
            ids = torch.full((len(ch), L), tok.pad_token_id); att = torch.zeros_like(ids)
            for j, r in enumerate(ch): ids[j, :len(r["input_ids"])] = torch.tensor(r["input_ids"]); att[j, :len(r["input_ids"])] = 1
            with torch.no_grad(), amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.argmax(-1).cpu()
            for j, r in enumerate(ch):
                pred.setdefault(r["sid"], []).extend(int(lg[j, k]) for k, l in enumerate(r["labels"]) if l != -100)
        yt, yp = [], []
        for si, r in enumerate(d):
            g = [NAMES[t] for t in r[key]]; pp = [NAMES[t] for t in pred.get(si, [])]
            pp = (pp + ["O"] * len(g))[:len(g)]
            yt += g + ["O"]; yp += pp + ["O"]
        T, P = ents(yt), ents(yp); c = len(T & P)
        pr, rc = c / max(1, len(P)), c / max(1, len(T))
        return 100.0 * (2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    fr = Dataset.from_list(feats(tr)).remove_columns(["sid"])
    from transformers import DataCollatorForTokenClassification
    dl = torch.utils.data.DataLoader(fr, batch_size=BS, shuffle=True, collate_fn=DataCollatorForTokenClassification(tok), generator=torch.Generator().manual_seed(a.seed))
    dev_fn = lambda: f1(dv)
    if a.track_val:   # gated H144 diag: eval-only (no dropout/RNG use), so training and selection are identical to a normal run
        TV = {c.split(".", 1)[1]: load_dataset(X, c, split="validation") for c in cfgs if c.split(".", 1)[1] != "en"}
        TV = {l: d.select(range(min(a.track_val, len(d)))) for l, d in TV.items()}; res["track"] = []
        def dev_fn():
            s = f1(dv); res["track"].append({"en_dev": s, **{l: f1(d) for l, d in TV.items()}}); return s
    res["train"] = train(model, dl, dev_fn)
    res["test"] = {}
    for c in cfgs:
        try: d = load_dataset(X, c, split="test")
        except Exception as e: print("no test", c, repr(e)[:80]); continue
        res["test"][c.split(".", 1)[1]] = f1(d); print(c, f"{res['test'][c.split('.', 1)[1]]:.2f}", flush=True)

# ---------------- QA
else:
    sys.path.insert(0, "/home/tudao/jepa-humor/experiment/master_xlm/sinoxenic/src")
    from jepa_humor.finetune_xlm import _prepare_train_features, _prepare_val_features, _postprocess, _run_inference, _xtreme_score
    DS = 128
    if a.task == "squad": tr = load_dataset("rajpurkar/squad", split="train")
    else: tr = load_dataset(X, "tydiqa", split="train").filter(lambda r: r["id"].startswith("english-"))
    if a.n_train: tr = tr.shuffle(seed=0).select(range(a.n_train))
    f = tr.map(lambda x: _prepare_train_features(x, tok, ML, DS), batched=True, remove_columns=tr.column_names)
    model = AutoModelForQuestionAnswering.from_pretrained(a.model).to(dev)
    res["train"] = train(model, loader(f, ["input_ids", "attention_mask", "start_positions", "end_positions"]))
    if a.save_model: model.save_pretrained(a.save_model)   # 2026-12-10 gated DIAG (MLM t-SNE): --save_model now also covers squad/tydiqa; "" = unchanged
    def qa(ex, lang):
        ex = lim(ex)
        fe = ex.map(lambda x: _prepare_val_features(x, tok, ML, DS), batched=True, remove_columns=ex.column_names); fd = fe.to_dict()
        s, e = _run_inference(model, fd, dev, 128, True)
        preds = _postprocess(ex.to_dict(), fd, s, e)
        em, f1_ = _xtreme_score(preds, [{"id": x["id"], "answers": x["answers"]} for x in ex], lang)
        if a.save_preds: SP[lang] = preds   # 2026-12-10 gated DIAG (TyDiQA qov mechanism): per-question predicted answers; "" = unchanged
        return {"f1": f1_, "em": em, "n": len(ex)}
    SP = {}
    res["test"] = {}
    if a.task == "squad":
        for l in "ar de el en es hi ru th tr vi zh".split():   # XTREME's 11 XQuAD languages (no ro)
            try: res["test"][f"xquad.{l}"] = qa(load_dataset(X, f"XQuAD.{l}", split="validation"), l); print("xquad", l, res["test"][f"xquad.{l}"], flush=True)
            except Exception as e: print("skip xquad", l, repr(e)[:80])
        for l in "ar de en es hi vi zh".split():
            res["test"][f"mlqa.{l}"] = qa(load_dataset(X, f"MLQA.{l}.{l}", split="test"), l); print("mlqa", l, res["test"][f"mlqa.{l}"], flush=True)
    else:
        CODE = {"arabic": "ar", "bengali": "bn", "english": "en", "finnish": "fi", "indonesian": "id", "korean": "ko", "russian": "ru", "swahili": "sw", "telugu": "te"}
        dv = load_dataset(X, "tydiqa", split="validation")
        for name, l in CODE.items():
            res["test"][f"tydiqa.{l}"] = qa(dv.filter(lambda r: r["id"].startswith(name + "-")), l); print("tydiqa", l, res["test"][f"tydiqa.{l}"], flush=True)

def avg(keys):
    v = [res["test"][k]["f1"] if isinstance(res["test"][k], dict) else res["test"][k] for k in keys]
    return float(np.mean(v)) if v else None
T = res["test"]
if a.task == "squad":
    res["avg"] = {"xquad": avg([k for k in T if k.startswith("xquad.")]), "mlqa": avg([k for k in T if k.startswith("mlqa.")])}
else:
    res["avg"] = {a.task: avg(list(T))}
res["minutes"] = (time.time() - t0) / 60
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
if a.task in ("squad", "tydiqa") and a.save_preds: json.dump(SP, open(a.save_preds, "w"))   # gated DIAG, see --save_preds
print("DONE", json.dumps(res["avg"]), f"{res['minutes']:.1f} min", flush=True)
