"""100-step smoke test for both matched arms. For each arm:
  parity  100-step run of the unmodified pretrain_x.py vs train.py (same 3,200 rows): final encoder weights compared
  resume  first 100 steps of the full schedule, uninterrupted vs stopped at 50 and resumed: all model weights compared
  ft      one tiny fine-tune and scoring pass (selection set only)
Writes exp001/frozen/smoke_report.json. Usage: python -I exp001/smoke.py [--arms mlm mcm]   Needs 12 GB free disk."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
import torch
from safetensors.torch import load_file
REPO = Path(__file__).resolve().parents[1]; C = json.load(open(REPO / "exp001/config.json")); W = Path.home() / "research/runs/exp001_smoke"; S = REPO / "experiment/master_xlm/sinoxenic"; DATA = Path(C["corpus_dir"]).expanduser() / "pretrain.jsonl"
p = argparse.ArgumentParser(); p.add_argument("--arms", nargs="+", default=["mlm", "mcm"]); a = p.parse_args(); assert shutil.disk_usage(Path.home()).free > 12e9, "need 12 GB free"
shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True); REP = {}; OK = True; gb = lambda q: round(sum(f.stat().st_size for f in ([q] if q.is_file() else q.rglob("*")) if f.is_file()) / 2**30, 2)
def sh(args, log, env=None):
    t = time.time(); r = subprocess.run(args, stdout=open(W / log, "w"), stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})
    if r.returncode: print(open(W / log).read()[-3000:]); sys.exit(f"FAILED: {log} (exit {r.returncode})")
    return time.time() - t
def cmp(x, y): assert x.keys() == y.keys(); return max(float((x[k].float() - y[k].float()).abs().max()) for k in x)
train = lambda arm, out, *e: [sys.executable, "-I", str(REPO / "exp001/train.py"), "--arm", arm, "--out", str(W / out), *e]
enc = lambda d: load_file(W / d / "encoder/model.safetensors"); last = lambda d: [json.loads(l) for l in open(W / d / "metrics.jsonl")]
for arm in a.arms:
    A = C["arms"][arm]; P = C["pretrain"]; r = REP[arm] = {}
    x = ["--obj", A["obj"], "--mask", A["mask"], "--data", str(DATA), "--out", str(W / "orig"), "--lr", str(P["lr_enc"]), "--epochs", "1", "--bs", str(P["bs"]), "--max_len", str(P["max_len"]), "--max_rows", "3200", "--seed", str(P["seed"])]
    if A["obj"] == "jcls": x += ["--inv_weight", str(A["inv_weight"]), "--std_weight", str(A["std_weight"]), "--cov_weight", str(A["cov_weight"]), "--knn", str(A["knn_weight"]), "--ema_const", str(A["ema"]), "--target_eval", "1"]
    sh([sys.executable, str(S / "pretrain_x.py"), *x], f"{arm}_orig.log", {"PYTHONPATH": f"{REPO / 'exp001/shims'}:{S / 'src'}"}); sh(train(arm, "mine", "--max-rows", "3200", "--epochs", "1"), f"{arm}_mine.log")
    o, m = json.load(open(W / "orig/pretrain.json")), json.load(open(W / "mine/pretrain.json")); r["parity"] = dict(max_weight_diff=cmp(enc("orig"), enc("mine")), loss_original=o["epochs"][0]["loss"], loss_ours=m["epoch_loss"][0], steps=[o["steps"], m["steps"]]); shutil.rmtree(W / "orig"); print(arm, r["parity"], flush=True)
    sh([sys.executable, "-I", str(REPO / "exp001/evaluate.py"), "run", "--encoder", str(W / "mine/encoder"), "--out", str(W / f"{arm}_ft.json"), "--smoke"], f"{arm}_ft.log"); f = json.load(open(W / f"{arm}_ft.json")); r["finetune"] = dict(train_steps=f["train_steps"], train_minutes=f["train_minutes"], vram_gb=f["vram_gb"], avg_f1_meaningless=f["avg_f1"]); shutil.rmtree(W / "mine")
    sh(train(arm, "full", "--stop-after", "100"), f"{arm}_100.log"); M = {q["step"]: q for q in last("full")}; r["ckpt_gb"] = gb(W / "full/ckpt.pt"); whole = torch.load(W / "full/ckpt.pt", map_location="cpu", weights_only=False)["model"]; shutil.rmtree(W / "full")
    sh(train(arm, "split", "--stop-after", "50"), f"{arm}_50.log"); sh(train(arm, "split", "--stop-after", "100"), f"{arm}_resume.log"); z = torch.load(W / "split/ckpt.pt", map_location="cpu", weights_only=False)["model"]; N = {q["step"]: q for q in last("split")}
    r["resume"] = dict(max_weight_diff=cmp(whole, z), same_batches=M[100]["batch_crc"] == N[100]["batch_crc"]); del whole, z; shutil.rmtree(W / "split")
    r["run"] = dict(loss={s: M[s]["loss"] for s in M}, masked=M[100]["masked"], batch_crc=M[100]["batch_crc"], s_per_step=(M[100]["s_per_step"] * 100 - M[50]["s_per_step"] * 50) / 50, vram_gb=M[100]["vram_gb"]); print(arm, r["resume"], r["run"], flush=True)
    OK &= r["parity"]["max_weight_diff"] <= 1e-6 and r["resume"]["max_weight_diff"] <= 1e-6 and r["resume"]["same_batches"]
same = len({REP[m]["run"]["batch_crc"] for m in a.arms}) == 1; OK &= same; out = dict(passed=bool(OK), arms_see_identical_batches_and_masks=same, gpu=torch.cuda.get_device_name(), arms=REP)
(REPO / "exp001/frozen/smoke_report.json").write_text(json.dumps(out, indent=1)); print("SMOKE", "PASS" if OK else "FAIL"); sys.exit(not OK)
