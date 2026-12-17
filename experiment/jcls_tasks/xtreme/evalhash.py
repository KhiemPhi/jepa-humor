"""Hashes of every XTREME eval sentence (for deduplicating pretraining data). build() caches to eval_hashes.bin.
Sources: every cached google/xtreme config (non-train splits), facebook/xnli dev/test (15 langs), mteb Tatoeba (112),
BUCC 2018 sample + training corpora. QA contexts are also split into sentences."""
import glob, hashlib, io, os, re, tarfile, unicodedata
CACHE = "/home/tudao/jepa-humor/experiment/jcls_tasks/xtreme/eval_hashes.bin"
def norm(s): return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s).lower())
def h(s):
    n = norm(s) if s else ""
    return hashlib.blake2b(n.encode(), digest_size=8).digest() if len(n) >= 4 else None
def build():
    if os.path.exists(CACHE):
        b = open(CACHE, "rb").read(); return {b[i:i + 8] for i in range(0, len(b), 8)}
    from datasets import load_dataset
    C = f"{os.environ['HF_HOME']}/datasets"; E = set()
    def add(s):
        k = h(s)
        if k: E.add(k)
    SENT = re.compile(r"(?<=[.!?。！？])\s*")
    def add_ds(d):
        for sp in d:
            if sp == "train": continue
            for r in d[sp]:
                for k in ("premise", "hypothesis", "sentence1", "sentence2", "question", "source_sentence", "target_sentence"):
                    if isinstance(r.get(k), str): add(r[k])
                if "context" in r:
                    add(r["context"])
                    for s in SENT.split(r["context"]): add(s)
                if "tokens" in r: add(" ".join(r["tokens"])); add("".join(r["tokens"]))
    for cfg in sorted(os.listdir(f"{C}/google___xtreme")): add_ds(load_dataset("google/xtreme", cfg)); print("eval", cfg, len(E), flush=True)
    for l in "ar bg de el en es fr hi ru sw th tr ur vi zh".split(): add_ds(load_dataset("facebook/xnli", l))
    for cfg in sorted(os.listdir(f"{C}/mteb___tatoeba-bitext-mining")):
        for r in load_dataset("mteb/tatoeba-bitext-mining", cfg, split="test"): add(r["sentence1"]); add(r["sentence2"])
    for f in sorted(glob.glob("/tmp/tudao/xtreme_raw/bucc/*.tar.bz2")):
        with tarfile.open(f, "r:bz2") as t:
            for m in t.getmembers():
                if not m.isfile() or m.name.endswith("gold"): continue
                for line in io.TextIOWrapper(t.extractfile(m), encoding="utf-8", errors="ignore"):
                    p = line.rstrip("\n").split("\t")
                    if len(p) == 2: add(p[1])
    print("eval hashes", len(E), flush=True)
    open(CACHE, "wb").write(b"".join(sorted(E)))
    return E
