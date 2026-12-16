"""Smoke test for pretraining seeds and the MCM controls. Writes exp003/frozen/smoke_report.json. Usage: python -I exp003/smoke.py   Needs 8 GB free."""
import json, shutil, subprocess, sys
from pathlib import Path
import torch
REPO = Path(__file__).resolve().parents[1]; R = Path.home() / "research/runs"; W = R / "exp003_smoke"; shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True); assert shutil.disk_usage(W).free > 8e9
REP, OK = {}, {}; met = lambda d: {j["step"]: j for j in map(json.loads, open(d / "metrics.jsonl"))}
def run(v, seed, name, *e, stop=100):
    r = subprocess.run([sys.executable, "-I", str(REPO / "exp003/train_seed.py"), "--variant", v, "--pretrain-seed", str(seed), "--out", str(W / name), *(["--stop-after", str(stop)] if stop else []), "--ckpt-every", "100000", *e], capture_output=True, text=True)
    if r.returncode: sys.exit(f"FAILED {name}: {(r.stdout + r.stderr)[-3000:]}")
    w = None
    if (W / name / "ckpt.pt").exists(): w = {k: t.clone() for k, t in torch.load(W / name / "ckpt.pt", map_location="cpu", weights_only=False)["model"].items() if k.startswith("encoder.")}; (W / name / "ckpt.pt").unlink()
    print("ran", name, flush=True); return met(W / name), w
same = lambda a, b: all(torch.equal(a[k], b[k]) for k in a)
for v, pilot in (("mcm", "exp001/mcm"), ("mlm", "exp001/mlm"), ("mlm15dyn", "exp002/mlm15dyn")):          # seed 42 through the new code must repeat the earlier runs
    m, _ = run(v, 42, f"{v}42"); p = met(R / pilot); OK[f"{v}: seed 42 repeats the earlier run at steps 1, 50, 100"] = all(m[s][k] == p[s][k] for s in (1, 50, 100) for k in ("loss", "grad_norm", "batch_crc"))
M, WT = {}, {}
for v in ("mcm", "mlm", "mlm15dyn", "mcm_rand", "mcm_nomask"): M[v], WT[v] = run(v, 43, f"{v}43")
m2, w2 = run("mcm", 43, "mcm43b"); OK["mcm: seed 43 run twice gives identical weights"] = same(WT["mcm"], w2); OK["seed 43 differs from seed 42"] = m2[100]["batch_crc"] != met(R / "exp001/mcm")[100]["batch_crc"]
OK["mcm and mlm see identical batches and masks"] = M["mcm"][100]["batch_crc"] == M["mlm"][100]["batch_crc"]; REP["masked_fraction"] = {v: M[v][100]["masked"] for v in M}
OK["random control masks the same share of tokens (within 2%)"] = abs(M["mcm_rand"][100]["masked"] / M["mcm"][100]["masked"] - 1) < .02; OK["no-mask control masks nothing"] = M["mcm_nomask"][100]["masked"] == 0
i = lambda v: [json.loads(l)["idx"] for l in open(W / f"{v}43/steps.jsonl")]; OK["controls see the same rows in the same order"] = i("mcm") == i("mcm_rand") == i("mcm_nomask"); del WT, w2
run("mcm", 43, "snap", stop=255); s = W / "snap/snap250"; from transformers import AutoModel; OK["snapshot loads: student, teacher, predictor"] = all(AutoModel.from_pretrained(s / d, add_pooling_layer=False) is not None for d in ("encoder", "teacher")) and len(torch.load(s / "predictor.pt")) > 0; shutil.rmtree(W / "snap")
run("mlm", 43, "end", "--max-rows", "3200", "--epochs", "1", stop=0); r = subprocess.run([sys.executable, "-I", str(REPO / "exp001/evaluate.py"), "run", "--encoder", str(W / "end/encoder"), "--out", str(W / "ft.json"), "--smoke"], capture_output=True, text=True); OK["finished encoder fine-tunes and scores"] = r.returncode == 0; OK["seed recorded in pretrain.json"] = json.load(open(W / "end/pretrain.json"))["config"]["pretrain"]["seed"] == 43
REP.update(passed=all(OK.values()), checks=OK, loss_step100={v: M[v][100]["loss"] for v in M}, s_per_step={v: M[v][100]["s_per_step"] for v in M}, vram_gb={v: M[v][100]["vram_gb"] for v in M}); (REPO / "exp003/frozen/smoke_report.json").write_text(json.dumps(REP, indent=1)); shutil.rmtree(W); print(json.dumps(REP, indent=1)); sys.exit(not REP["passed"])
