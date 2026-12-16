"""Download every public dataset referenced by the repo (all branches). Resumable; writes MANIFEST.json (source, revision, rows/bytes, sha256).
Usage: python audit/download_datasets.py [--groups mcm hf wiki tapt misc beir dpr psgs]
HF datasets go to $HF_HOME (so load_dataset() in the repo finds them); everything else to $JEPA_DATA (default ~/research/datasets/jepa-humor)."""
import argparse, hashlib, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
os.environ.setdefault("HF_HOME", str(Path.home() / "research/cache/huggingface"))
ROOT = Path(os.environ.get("JEPA_DATA", Path.home() / "research/datasets/jepa-humor")); RAW = ROOT / "raw"
MAN = ROOT / "MANIFEST.json"
man = json.loads(MAN.read_text()) if MAN.exists() else {}
def rec(k, **v):
    man[k] = {**v, "when": time.strftime("%F %T")}; ROOT.mkdir(parents=True, exist_ok=True); MAN.write_text(json.dumps(man, indent=1, ensure_ascii=False))
    print(("OK   " if v.get("status") == "ok" else "FAIL ") + k, {a: b for a, b in v.items() if a not in ("sha256",)}, flush=True)
def done(k): return man.get(k, {}).get("status") == "ok"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
def url(key, u, dest, unzip=False, drop_zip=False):
    if done(key): return
    dest = RAW / dest; dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        import urllib.request
        size = int(urllib.request.urlopen(urllib.request.Request(u, method="HEAD"), timeout=60).headers.get("Content-Length") or -1)
        if not (dest.exists() and dest.stat().st_size == size): subprocess.run(["curl", "-fsSL", "--retry", "5", "--retry-delay", "5", "-C", "-", "-o", str(dest), u], check=True)
        info = dict(status="ok", url=u, path=str(dest), bytes=dest.stat().st_size, sha256=sha(dest))
        if unzip:
            out = dest.with_suffix(""); out.mkdir(exist_ok=True)
            with zipfile.ZipFile(dest) as z: z.extractall(out)     # zipfile strips absolute paths and '..'
            info["extracted_to"] = str(out)
            if drop_zip: dest.unlink(); info["zip_removed_after_extract"] = True
        rec(key, **info)
    except Exception as e: rec(key, status="fail", url=u, error=repr(e)[:300])
def hf(name, config=None):
    key = f"hf:{name}" + (f"/{config}" if config else "")
    if done(key): return
    from datasets import load_dataset
    for t in range(8):
        try:
            d = load_dataset(name, config) if config else load_dataset(name)
            rec(key, status="ok", revision=revision(name), rows={s: len(x) for s, x in d.items()}); return
        except Exception as e:
            if "429" not in repr(e) or t == 7: rec(key, status="fail", error=repr(e)[:300]); return
            print(f"rate limited on {key}; waiting 320 s", flush=True); time.sleep(320)     # HF quota window is 5 min
_REV = {}
def revision(name):
    if name not in _REV:
        from huggingface_hub import HfApi
        _REV[name] = HfApi().dataset_info(name).sha
    return _REV[name]
def configs(name):
    from datasets import get_dataset_config_names
    return get_dataset_config_names(name)

def mcm():
    for p in ("en-de", "en-es", "de-es", "en-fr", "es-fr", "en-vi", "en-zh"):
        url(f"muse/{p}", f"https://dl.fbaipublicfiles.com/arrival/dictionaries/{p}.txt", f"muse/{p}.txt")
    url("unihan", "https://www.unicode.org/Public/UCD/latest/ucd/Unihan.zip", "Unihan.zip", unzip=True)
    url("mlqa_v1", "https://dl.fbaipublicfiles.com/MLQA/MLQA_V1.zip", "MLQA_V1_zip/MLQA_V1.zip", unzip=True)
    url("xnli_1.0", "https://dl.fbaipublicfiles.com/XNLI/XNLI-1.0.zip", "XNLI-1.0.zip", unzip=True)
    url("xnli_mt_1.0", "https://dl.fbaipublicfiles.com/XNLI/XNLI-MT-1.0.zip", "XNLI-MT-1.0.zip", unzip=True)
    key = "mlqa_translate_train"
    url(key, "https://dl.fbaipublicfiles.com/MLQA/mlqa-translate-train.tar.gz", "mlqa_translate/mlqa-translate-train.tar.gz")
    import tarfile
    if done(key) and not (RAW / "mlqa_translate/x").exists():
        with tarfile.open(RAW / "mlqa_translate/mlqa-translate-train.tar.gz") as t: t.extractall(RAW / "mlqa_translate/x", filter="data")
    hf("rajpurkar/squad")
    for c in configs("google/xquad"): hf("google/xquad", c)
    for c in configs("google/xtreme"): hf("google/xtreme", c)
    hf("facebook/xnli", "all_languages")
def hfg():
    for c in ("cola", "sst2", "mrpc", "qqp", "stsb", "mnli", "mnli_matched", "mnli_mismatched", "qnli", "rte", "wnli", "ax"): hf("nyu-mll/glue", c)
    for c in configs("aps/super_glue"): hf("aps/super_glue", c)
    for c in configs("AI-Secure/adv_glue"): hf("AI-Secure/adv_glue", c)
    hf("facebook/anli"); hf("stanfordnlp/snli"); hf("allenai/swag", "regular"); hf("CreativeLang/ColBERT_Humor_Detection")
    for s in ("train", "dev", "test"):
        url(f"hover/{s}", f"https://raw.githubusercontent.com/hover-nlp/hover/main/data/hover/hover_{s}_release_v1.1.json", f"hover/hover_{s}_release_v1.1.json")
LANGS = ["en", "es", "de", "el", "ru", "tr", "ar", "vi", "th", "zh", "hi"]
def wiki():
    """Same rows as load_hf_splits' capped loader (first N stream rows per language, blanks dropped), saved under the cache path the repo looks up."""
    from datasets import load_dataset, Dataset
    caps = (1000, 2000, 4000, 10000); cfg = [f"20231101.{l}" for l in LANGS]
    root = Path(os.environ.get("HF_DATASETS_CACHE") or Path.home() / ".cache/huggingface/datasets") / "capped_subsets"
    keyf = lambda n: f"wikimedia_wikipedia__{'_'.join(cfg)}__n{n}"
    if all(done(f"wiki/cap{n}") for n in caps): return
    try:
        rows = []
        for sub in cfg:
            for i, r in enumerate(load_dataset("wikimedia/wikipedia", sub, split="train", streaming=True)):
                if i >= max(caps): break
                t = (r.get("text") or "").strip()
                if t: rows.append((i, t, sub))
            print("wiki", sub, len(rows), flush=True)
        for n in caps:
            d = Dataset.from_list([{"text": t, "lang": s} for i, t, s in rows if i < n]); p = root / keyf(n); p.parent.mkdir(parents=True, exist_ok=True)
            d.save_to_disk(str(p)); rec(f"wiki/cap{n}", status="ok", path=str(p), rows=len(d))
    except Exception as e: rec("wiki", status="fail", error=repr(e)[:300])
def tapt():
    for t in ("chemprot", "rct-20k", "citation_intent", "sciie", "hyperpartisan_news", "ag", "amazon", "imdb"):
        for s in ("train", "dev", "test"):
            url(f"tapt/{t}/{s}", f"https://allennlp.s3-us-west-2.amazonaws.com/dont_stop_pretraining/data/{t}/{s}.jsonl", f"dont_stop_pretraining/{t}/{s}.jsonl")
def misc(): hf("Tevatron/msmarco-passage-corpus")
BEIR = ["scifact", "nfcorpus", "arguana", "scidocs", "fiqa", "trec-covid", "webis-touche2020", "quora", "cqadupstack", "nq", "dbpedia-entity", "hotpotqa", "fever", "climate-fever", "msmarco"]
def beir():
    for d in BEIR:
        if shutil.disk_usage(ROOT).free < 20e9: rec(f"beir/{d}", status="fail", error="stopped: <20 GB free"); return
        url(f"beir/{d}", f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{d}.zip", f"beir_zip/{d}.zip", unzip=True, drop_zip=True)
def dpr():
    for d in ("nq", "trivia", "webquestions", "curatedtrec"):
        url(f"dpr/{d}", f"https://dl.fbaipublicfiles.com/dpr/data/retriever/biencoder-{d}-train.json.gz", f"dpr/biencoder-{d}-train.json.gz")
def psgs():
    if shutil.disk_usage(ROOT).free < 25e9: rec("dpr/psgs_w100", status="fail", error="skipped: <25 GB free"); return
    url("dpr/psgs_w100", "https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz", "dpr/psgs_w100.tsv.gz")
G = dict(mcm=mcm, hf=hfg, wiki=wiki, tapt=tapt, misc=misc, beir=beir, dpr=dpr, psgs=psgs)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--groups", nargs="+", default=list(G), choices=list(G)); a = ap.parse_args()
    for g in a.groups:
        print(f"=== {g}", flush=True)
        try: G[g]()
        except Exception as e: rec(f"group:{g}", status="fail", error=repr(e)[:300])
    bad = [k for k, v in man.items() if v.get("status") != "ok"]; print("DONE; failures:", bad or "none")
