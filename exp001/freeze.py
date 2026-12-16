"""Freeze or verify everything Experiment 001 depends on. Usage: python -I exp001/freeze.py --write | --verify   (exit 1 on any difference)"""
import hashlib, importlib.metadata as md, json, subprocess, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]; C = json.load(open(REPO / "exp001/config.json")); D = Path(C["corpus_dir"]).expanduser(); S = "experiment/master_xlm/sinoxenic/"; OUT = REPO / "exp001/frozen/manifest.json"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
def state():
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    snap = Path(snapshot_download(C["model"], revision=C["revision"], local_files_only=True)); files = lambda p: {f.name: sha(f) for f in sorted(p.iterdir()) if f.is_file()}; n = lambda f: sum(1 for _ in open(f, "rb"))
    code = ["exp001/" + f for f in ("config.json", "train.py", "evaluate.py", "build_corpus.py", "smoke.py", "launch.sh", "shims/gpu_gate.py")] + [S + "src/jepa_humor/" + f for f in ("jepa.py", "train_ssl.py", "finetune_xlm.py", "utils.py", "data.py")] + [S + "pretrain_x.py", "experiment/jcls_tasks/xtreme/xtreme_ft.py"]
    test = load_dataset("google/xtreme", "tydiqa", split="validation").to_list(); smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return dict(corpus=files(D), rows={f.stem: n(f) for f in sorted(D.glob("*.jsonl"))}, locked_test=dict(source="google/xtreme tydiqa validation", rows=len(test), sha256=hashlib.sha256(json.dumps(test, sort_keys=True, ensure_ascii=False).encode()).hexdigest()),
                source_files={f: sha(D.parent / "rebuilt/clean" / f) for f in ("tydiqa_goldp_train.clean.jsonl", "tydiqa_qovC.xtreme_cog.jsonl")}, model=dict(name=C["model"], revision=C["revision"], files=files(snap)), code={f: sha(REPO / f) for f in code},
                git_commit=subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(), environment={**{k: md.version(k) for k in ("torch", "transformers", "tokenizers", "datasets", "numpy", "safetensors")}, "python": sys.version.split()[0], "gpu_driver": smi})
s = state()
if "--write" in sys.argv: OUT.write_text(json.dumps(s, indent=1)); print("written", OUT); sys.exit()
def diff(x, y, p=""):
    if isinstance(x, dict) and isinstance(y, dict): return [d for k in sorted({*x, *y}) for d in diff(x.get(k), y.get(k), f"{p}/{k}")]
    return [] if x == y else [f"{p}: frozen {x} now {y}"]
f = json.load(open(OUT)); print("frozen at commit", f.pop("git_commit")[:8], "| now at", s.pop("git_commit")[:8], "(informational; file hashes are what is checked)")
d = diff(f, s); print("\n".join(d) or "manifest verified: no differences"); sys.exit(bool(d))
