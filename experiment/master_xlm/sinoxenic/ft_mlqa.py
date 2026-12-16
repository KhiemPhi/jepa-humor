"""SQuAD v1.1 (en) finetune -> MLQA test G-XLT matrix: F1/EM for every (context lang, question lang) pair over
en, ar, de, es, hi, vi, zh (49 cells). Scoring = the repo's port of the official MLQA scorer, in the context
(= answer) language. Feature prep / span postprocessing reused from jepa_humor.finetune_xlm."""
import argparse, json, os, random, time
import numpy as np, torch
from torch import amp
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, get_linear_schedule_with_warmup
from jepa_humor.finetune_xlm import _prepare_train_features, _prepare_val_features, _postprocess, _run_inference, _xtreme_score

LANGS = ["en", "ar", "de", "es", "hi", "vi", "zh"]
MLQA = "/tmp/tudao/sinoxenic/raw/MLQA_V1/test"
p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=42); p.add_argument("--epochs", type=int, default=2)
p.add_argument("--lr", type=float, default=3e-5); p.add_argument("--bs", type=int, default=32)
p.add_argument("--n_train", type=int, default=0); p.add_argument("--langs", default=",".join(["en", "ar", "de", "es", "hi", "vi", "zh"]))
p.add_argument("--save_model", default="")   # 2026-12-10 gated DIAG (MLM t-SNE): save the fine-tuned QA model here after training; "" = unchanged
a = p.parse_args()
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
dev = torch.device("cuda")
from gpu_gate import wait_for_gpu; wait_for_gpu()   # 2026-11-19: wait for room instead of OOM
tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base")
model = AutoModelForQuestionAnswering.from_pretrained(a.model).to(dev)
ML, DS = 384, 128

sq = load_dataset("rajpurkar/squad", split="train")
if a.n_train: sq = sq.select(range(a.n_train))   # smoke tests only
LANGS = a.langs.split(",")
feats = sq.map(lambda x: _prepare_train_features(x, tok, ML, DS), batched=True, remove_columns=sq.column_names)
feats.set_format("torch", columns=["input_ids", "attention_mask", "start_positions", "end_positions"])
dl = torch.utils.data.DataLoader(feats, batch_size=a.bs, shuffle=True, generator=torch.Generator().manual_seed(a.seed))
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
steps = a.epochs * len(dl)
sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
t0 = time.time(); model.train()
for ep in range(a.epochs):
    for b in dl:
        b = {k: v.to(dev) for k, v in b.items()}
        with amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**b).loss
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
    print(f"epoch {ep} done, {(time.time()-t0)/60:.1f} min", flush=True)
if a.save_model: model.save_pretrained(a.save_model)   # 2026-12-10 gated DIAG

def load_mlqa(c, q):
    d = json.load(open(f"{MLQA}/test-context-{c}-question-{q}.json"))
    rows = []
    for art in d["data"]:
        for para in art["paragraphs"]:
            for qa in para["qas"]:
                rows.append({"id": qa["id"], "context": para["context"], "question": qa["question"],
                             "answers": {"text": [x["text"] for x in qa["answers"]],
                                         "answer_start": [x["answer_start"] for x in qa["answers"]]}})
    return Dataset.from_list(rows)

res = {}
for c in LANGS:
    for q in LANGS:
        ex = load_mlqa(c, q)
        f = ex.map(lambda x: _prepare_val_features(x, tok, ML, DS), batched=True, remove_columns=ex.column_names)
        fd = f.to_dict()
        s, e = _run_inference(model, fd, dev, 128, True)
        preds = _postprocess(ex.to_dict(), fd, s, e)
        em, f1 = _xtreme_score(preds, [{"id": x["id"], "answers": x["answers"]} for x in ex], c)
        res[f"{c}-{q}"] = {"f1": f1, "em": em, "n": len(ex)}
        print(f"context {c} question {q}: F1 {f1:.2f} EM {em:.2f} (n={len(ex)})", flush=True)
res["avg_f1_all49"] = float(np.mean([v["f1"] for k, v in res.items() if "-" in k]))
res["avg_f1_xlt_diag"] = float(np.mean([res[f"{l}-{l}"]["f1"] for l in LANGS]))
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump({"args": vars(a), "gxlt": res, "minutes": (time.time() - t0) / 60}, open(a.out, "w"), indent=1)
print("done", res["avg_f1_all49"], res["avg_f1_xlt_diag"])
