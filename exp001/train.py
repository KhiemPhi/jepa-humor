"""Experiment 001 pretraining: pretrain_x.py's jcls / mlm paths, plus step limit, JSON logs, checkpoints and exact resume.
pretrain_x.py itself is not modified; smoke.py checks that this file gives the same weights as that script.
Rerun the same command to resume. SIGTERM or Ctrl-C saves a checkpoint and exits with code 75.
Usage: python -I exp001/train.py --arm mlm|mcm|mlm15 --out DIR [--stop-after N] [--ckpt-every 1000] [--max-rows N --epochs E (tests only)]"""
import argparse, hashlib, json, math, os, random, signal, sys, time, zlib
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / "experiment/master_xlm/sinoxenic/src"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, torch
from transformers import AutoModel, AutoTokenizer
from jepa_humor.jepa import JEPA, MLMJEPA
from jepa_humor.train_ssl import build_optimizer_and_scheduler
p = argparse.ArgumentParser(); p.add_argument("--arm", required=True); p.add_argument("--out", required=True); p.add_argument("--stop-after", type=int, default=0)
p.add_argument("--ckpt-every", type=int, default=1000); p.add_argument("--log-every", type=int, default=50); p.add_argument("--max-rows", type=int, default=0); p.add_argument("--epochs", type=int, default=0)
a = p.parse_args(); assert not a.epochs or a.max_rows, "--epochs is for tests with --max-rows"
C = json.load(open(REPO / "exp001/config.json")); P, A = C["pretrain"], C["arms"][a.arm]; data = Path(C["corpus_dir"]).expanduser() / "pretrain.jsonl"; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
if (out / "pretrain.json").exists(): print("already finished:", out); sys.exit(0)
seed, bs, epochs = P["seed"], P["bs"], a.epochs or P["epochs"]; raw = data.read_bytes()
key = hashlib.sha256(json.dumps([C["model"], C["revision"], P, A, epochs, a.max_rows, hashlib.sha256(raw).hexdigest()], sort_keys=True).encode()).hexdigest()
rows = [json.loads(l) for l in raw.decode().splitlines()]; rows = rows[:a.max_rows] if a.max_rows else rows
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); dev = torch.device("cuda")
src = dict(pretrained_model_name_or_path=C["model"], revision=C["revision"]); tok = AutoTokenizer.from_pretrained(**src); SPECIAL = {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}

def overlap_tokens(offs, sids, spans): return {t for t, ((s, e), sid) in enumerate(zip(offs, sids)) if sid == 1 and e > s and any(s < b and e > a_ for a_, b in spans)}
class DS(torch.utils.data.Dataset):
    def __len__(self): return len(rows)
    def __getitem__(self, i):
        r = rows[i]; enc = tok(r["zh"], r["x"], truncation=True, max_length=P["max_len"], return_offsets_mapping=True); ids = enc["input_ids"]
        if A["mask"] == "cogx": sel = overlap_tokens(enc["offset_mapping"], enc.sequence_ids(), r["x_spans"])
        else:
            rng = np.random.default_rng([seed, i]); cand = [t for t, x in enumerate(ids) if x not in SPECIAL]; k = max(1, int(round(0.15 * len(cand))))
            sel = set(rng.choice(cand, size=min(k, len(cand)), replace=False).tolist()) if cand else set()
        return ids, [int(t in sel) for t in range(len(ids))]
def collate(b):
    L = max(len(x) for x, _ in b); ids = torch.full((len(b), L), tok.pad_token_id); att = torch.zeros_like(ids); msk = torch.zeros_like(ids)
    for j, (x, m) in enumerate(b): ids[j, :len(x)] = torch.tensor(x); att[j, :len(x)] = 1; msk[j, :len(m)] = torch.tensor(m)
    return ids, att, msk

base = AutoModel.from_pretrained(**src, add_pooling_layer=False); H, V = base.config.hidden_size, base.config.vocab_size; jepa = A["obj"] == "jcls"
if jepa: model = JEPA(base, hidden_size=H, pred_hid=512, ema_decay=A["ema"], use_cls=True, predictor_type="transformer", pred_max_length=256, inv_weight=A["inv_weight"], std_weight=A["std_weight"], cov_weight=A["cov_weight"], knn_weight=A["knn_weight"]).to(dev)
else: model = MLMJEPA(base, vocab_size=V, hidden_size=H, use_cls=True, bert_head=True, pretrained_head_from=C["model"], head_any=True).to(dev)
model.train()
if jepa and A["target_eval"]: model.target_encoder.eval()
gen = torch.Generator().manual_seed(seed); dl = torch.utils.data.DataLoader(DS(), batch_size=bs, shuffle=True, collate_fn=collate, num_workers=P["workers"], generator=gen, drop_last=True)
total = len(dl) * epochs; lr_head = float(max(2e-4, min(5e-4, 5e-4 * math.sqrt(4000 / max(1, total)))))
opt, sch = build_optimizer_and_scheduler(model, lr_pred=lr_head, lr_enc=P["lr_enc"], total_steps=total, model_type="jepa" if jepa else "mlm")
S = dict(step=0, ep=0, i=0, n_masked=0, n_tok=0, run=0.0, cnt=0, crc=0, epochs=[], secs=0.0, vram=0); ck = out / "ckpt.pt"
rng_get = lambda: dict(py=random.getstate(), np=np.random.get_state(), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()); gs = gen.get_state(); resume_rng = None
if ck.exists():
    z = torch.load(ck, map_location="cpu", weights_only=False); assert z["key"] == key, "checkpoint belongs to another config or corpus; use a new --out"
    model.load_state_dict(z["model"]); opt.load_state_dict(z["opt"]); sch.load_state_dict(z["sch"]); S = z["S"]; gs = z["gs"]; resume_rng = z["rng"]; del z; print(f"resumed at step {S['step']}", flush=True)
def save():
    t = out / "ckpt.tmp"; torch.save(dict(key=key, model=model.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), S=S, gs=gs, rng=rng_get()), t); os.replace(t, ck); print(f"checkpoint at step {S['step']}", flush=True)
stop = []; [signal.signal(s, lambda *_: stop.append(1)) for s in (signal.SIGTERM, signal.SIGINT)]
logf = open(out / "metrics.jsonl", "a"); print(f"arm={a.arm} rows={len(rows)} steps={total} lr_enc={P['lr_enc']} lr_head={lr_head:.3e} key={key[:12]}", flush=True); t0 = time.time() - S["secs"]; end = min(total, a.stop_after or total)
while S["ep"] < epochs and S["step"] < end and not stop:
    gen.set_state(gs); it = iter(dl)
    for _ in range(S["i"]): next(it)
    if resume_rng: random.setstate(resume_rng["py"]); np.random.set_state(resume_rng["np"]); torch.set_rng_state(resume_rng["cpu"]); torch.cuda.set_rng_state(resume_rng["cuda"]); resume_rng = None; t0 = time.time() - S["secs"]
    for ids, att, msk in it:
        S["crc"] = zlib.crc32(msk.numpy().tobytes(), zlib.crc32(ids.numpy().tobytes(), S["crc"])); ids, att, msk = ids.to(dev), att.to(dev), msk.to(dev); S["i"] += 1; S["n_masked"] += int(msk.sum()); S["n_tok"] += int(att.sum())
        if jepa or msk.sum() > 0:      # pretrain_x.py skips batches with nothing masked, for MLM only
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if jepa: loss, _, _ = model({"input_ids": ids, "attention_mask": att}, {"input_ids": ids.masked_fill(msk.bool(), tok.mask_token_id), "attention_mask": att}, None)
                else:
                    r = torch.rand(ids.shape, device=dev); inp = ids.clone(); sel = msk.bool(); inp[sel & (r < 0.8)] = tok.mask_token_id; rnd = sel & (r >= 0.8) & (r < 0.9); inp[rnd] = torch.randint(V, (int(rnd.sum()),), device=dev)
                    loss, _, _ = model({"input_ids": inp, "attention_mask": att}, {"input_ids": ids.masked_fill(~sel, -100), "attention_mask": att}, msk.float(), ignore_index=-100, sparse_loss=True)
            opt.zero_grad(set_to_none=True); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
            if jepa: model.update_target()
            l = float(loss); S["step"] += 1; S["run"] += l; S["cnt"] += 1
            if not math.isfinite(l): sys.exit(f"non-finite loss at step {S['step']}; last checkpoint kept")
            if S["step"] % a.log_every == 0 or S["step"] == 1:
                m = dict(step=S["step"], epoch=S["ep"], loss=l, epoch_mean=S["run"] / S["cnt"], grad_norm=float(gn), lr_enc=sch.get_last_lr()[1], masked=S["n_masked"] / S["n_tok"], batch_crc=S["crc"], s_per_step=(time.time() - t0) / S["step"], vram_gb=torch.cuda.max_memory_reserved() / 2**30); S["vram"] = max(S["vram"], m["vram_gb"])
                logf.write(json.dumps(m) + "\n"); logf.flush(); print(f"ep{S['ep']} step {S['step']}/{total} loss {l:.4f} mean {m['epoch_mean']:.4f} {m['s_per_step']:.3f}s/step {m['vram_gb']:.1f}GB", flush=True)
            S["secs"] = time.time() - t0
            if S["step"] % a.ckpt_every == 0 and S["step"] < end: save()
            if S["step"] >= end or stop: break
    del it
    if S["i"] >= len(dl): S["epochs"].append(S["run"] / max(1, S["cnt"])); print(f"[epoch {S['ep']}] loss {S['epochs'][-1]:.4f}", flush=True); S.update(ep=S["ep"] + 1, i=0, run=0.0, cnt=0); gs = gen.get_state()
if S["ep"] < epochs: save(); print("stopped early at step", S["step"]); sys.exit(75 if stop else 0)
model.encoder.save_pretrained(out / "encoder"); tok.save_pretrained(out / "encoder")
json.dump(dict(arm=a.arm, config=C, key=key, steps=S["step"], epoch_loss=S["epochs"], masked_frac=S["n_masked"] / S["n_tok"], batch_crc=S["crc"], minutes=S["secs"] / 60, vram_gb=S["vram"], torch=torch.__version__, gpu=torch.cuda.get_device_name()), open(out / "pretrain.json", "w"), indent=1)
ck.unlink(missing_ok=True); print("saved", out, flush=True)
