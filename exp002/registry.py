"""Builds the central registry from what is on disk. Usage: python -I exp002/registry.py -> reports/EXPERIMENT_REGISTRY.json"""
import csv, hashlib, json, subprocess
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]; H = Path.home() / "research"; C = json.load(open(REPO / "exp001/config.json")); M = json.load(open(REPO / "exp001/frozen/manifest.json"))
def sha(p):
    h = hashlib.sha256(); f = open(p, "rb")
    for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()
RUN = {"EXP001-MLM": ("exp001/mlm", "MLM, content-word mask fixed per row", "exp001/train.py --arm mlm", "c287dc2"), "EXP001-MCM": ("exp001/mcm", "MCM (CLS latent prediction, EMA .998)", "exp001/train.py --arm mcm", "c287dc2"),
       "EXP002-A": ("exp002/base", "Plain XLM-R, no continued pretraining", "exp001/evaluate.py --encoder base", "c287dc2 + exp002/"), "EXP002-B": ("exp002/mlm15dyn", "Standard MLM, random 15% redrawn every epoch", "exp002/patched_train.py --variant mlm15dyn", "c287dc2 + exp002/"),
       "EXP002-D (diagnostic)": ("exp002/mcm_probe", "MCM unchanged, instrumented, stopped at step 4000; no downstream result", "exp002/patched_train.py --variant mcm_probe --stop-after 4000", "c287dc2 + exp002/")}
for d in sorted((H / "runs/exp003").glob("*-s[0-9]*")): RUN[f"EXP003-{d.name}"] = (f"exp003/{d.name}", "Phase 3 replication, see exp003/PROTOCOL.md", "exp003/train_seed.py --variant {} --pretrain-seed {}".format(*d.name.rsplit("-s", 1)), (d / "git_commit.txt").read_text().strip()[:7])
out = dict(note="Development results only. TyDiQA dev (locked test) has not been scored by any run here.", repo_head=git("rev-parse", "HEAD"), branch=git("branch", "--show-current"), model=dict(name=C["model"], revision=C["revision"], files=M["model"]["files"]), corpus_sha256=M["corpus"], rows=M["rows"], environment=M["environment"],
           exp002_code_sha256={p.name: sha(p) for p in sorted((REPO / "exp002").iterdir()) if p.is_file()}, runs={})
for n, (d, what, cmd, commit) in RUN.items():
    p = H / "runs" / d; r = dict(path=str(p).replace(str(Path.home()), "~"), what=what, command=cmd, git=commit, pretrain_seed=None if "base" in d else 42, config=C["pretrain"] if "base" not in d else None)
    if (p / "pretrain.json").exists():
        j = json.load(open(p / "pretrain.json")); r.update(config=j["config"]["pretrain"], pretrain_seed=j["config"]["pretrain"]["seed"]); r.update({k: j[k] for k in ("key", "steps", "epoch_loss", "masked_frac", "batch_crc", "minutes", "vram_gb")})
    r["weights"] = {str(w.relative_to(p)): dict(gb=round(w.stat().st_size / 1e9, 2), sha256=sha(w)) for w in sorted([*p.rglob("*.safetensors"), *p.rglob("*.pt")])}
    r["finetune"] = {f.stem.split("_s")[1]: round(json.load(open(f))["avg_f1"], 4) for f in sorted((p / "ft").glob("selection_s??.json"))} if (p / "ft").exists() else {}
    r["files"] = {str(f.relative_to(p)): sha(f) for f in sorted(p.rglob("*")) if f.is_file() and f.suffix in (".json", ".jsonl", ".log") and "encoder" not in f.parts}; r["status"] = "complete" if len(r["finetune"]) == 5 else "diagnostic" if "probe" in d and r["weights"] else "incomplete"; out["runs"][n] = r
out["locked_test_files_found"] = [str(x) for x in (H / "runs").rglob("test_s*.json")]
json.dump(out, open(REPO / "reports/EXPERIMENT_REGISTRY.json", "w"), indent=1)
for n, r in out["runs"].items(): print(n, r["status"], r["finetune"], list(r["weights"]))
print("locked test files:", out["locked_test_files_found"])
