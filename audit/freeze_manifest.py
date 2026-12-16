"""Freeze or verify dataset checksums and split sizes. Never modifies a dataset.
  python -I audit/freeze_manifest.py --write    hash every file, count splits -> audit/frozen/{dataset_files.sha256,dataset_splits.json}
  python -I audit/freeze_manifest.py --add      hash only files not listed yet and append them; existing hashes are never changed
  python -I audit/freeze_manifest.py --verify [--only substring]   exit 1 on any changed, missing or unlisted file
dataset_files.sha256 is also readable by `cd ~ && sha256sum -c`."""
import argparse, collections, gzip, hashlib, json, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
H = Path.home(); D = H / "research/datasets/jepa-humor"; HUB = H / "research/cache/huggingface/hub"; W = H / ".cache/huggingface/datasets/capped_subsets"; REPO = Path(__file__).resolve().parents[1]
F = REPO / "audit/frozen"; SUMS, SPL = F / "dataset_files.sha256", F / "dataset_splits.json"
def files():
    L = [p for r in (D / "raw", D / "rebuilt", W) for p in r.rglob("*") if p.is_file()] + [p for r in HUB.glob("*/snapshots") for p in r.rglob("*") if p.is_file()] + [REPO / "src/jepa_humor/test_ann.json"]
    return sorted({str(p.relative_to(H)): p for p in L if not p.name.startswith("cache-") and p.name != "PROVENANCE.json"}.items())  # PROVENANCE.json is notes, not data
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22): h.update(b)
    return h.hexdigest()
def lines(p):
    with (gzip.open if p.suffix == ".gz" else open)(p, "rb") as f: return sum(1 for _ in f)
def squad(p): return sum(len(x["qas"]) for a in json.load(open(p))["data"] for x in a["paragraphs"])
def splits():
    R = D / "raw"; m = json.loads((D / "MANIFEST.json").read_text()); o = {k: dict(revision=v["revision"], rows=v["rows"]) for k, v in m.items() if v["status"] == "ok" and "revision" in v}
    o["not_downloaded"] = [k for k, v in m.items() if v["status"] != "ok"]
    o["mlqa_v1"] = {s: {"ctx-{}/q-{}".format(*re.findall(r"context-(\w+)-question-(\w+)\.", p.name)[0]): squad(p) for p in sorted((R / f"MLQA_V1_zip/MLQA_V1/MLQA_V1/{s}").glob("*.json"))} for s in ("dev", "test")}
    o["xtreme_squad_translate_train"] = {p.name: squad(p) for p in sorted((R / "xtreme_squad_translate_train").glob("*.json"))}
    o["mlqa_translate_train"] = {p.name: squad(p) for p in sorted((R / "mlqa_translate/x/mlqa-translate-train").glob("*.json"))}
    o["xnli_1.0"] = {s: lines(R / f"XNLI-1.0/XNLI-1.0/xnli.{s}.jsonl") for s in ("dev", "test")}; o["xnli_mt_1.0 (rows after header)"] = {p.name: lines(p) - 1 for p in sorted((R / "XNLI-MT-1.0/XNLI-MT-1.0/multinli").glob("*.tsv"))}
    o["tapt"] = {t.name: {s: lines(t / f"{s}.jsonl") for s in ("train", "dev", "test")} for t in sorted((R / "dont_stop_pretraining").iterdir())}; o["hover"] = {p.name: len(json.load(open(p))) for p in sorted((R / "hover").glob("*.json"))}
    o["beir"] = {str(c.parent.relative_to(R / "beir_zip")): dict(corpus=lines(c), queries=lines(c.parent / "queries.jsonl"), qrels={q.stem: lines(q) - 1 for q in sorted((c.parent / "qrels").glob("*.tsv"))}) for c in sorted((R / "beir_zip").rglob("corpus.jsonl")) if "__MACOSX" not in str(c)}
    o["wiki_capped"] = {k: v["rows"] for k, v in m.items() if k.startswith("wiki/")}; o["rebuilt"] = {str(p.relative_to(D / "rebuilt")): lines(p) for p in sorted((D / "rebuilt").rglob("*.jsonl"))}
    o["muse"] = {p.name: lines(p) for p in sorted((R / "muse").glob("*.txt"))}; o["advglue_test_ann.json"] = {k: len(v) for k, v in json.load(open(REPO / "src/jepa_humor/test_ann.json")).items()}
    return o
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True); g.add_argument("--write", action="store_true"); g.add_argument("--verify", action="store_true"); g.add_argument("--add", action="store_true"); ap.add_argument("--only", default=""); a = ap.parse_args(); t = time.time(); L = [(k, p) for k, p in files() if a.only in k]
    if a.write and (a.only or SUMS.exists()): sys.exit("refusing: --write is for a full first freeze; delete audit/frozen/dataset_files.sha256 on purpose to refreeze")
    if a.add: known = {l.rstrip("\n").split("  ", 1)[1] for l in open(SUMS)}; L = [(k, p) for k, p in L if k not in known]
    with ThreadPoolExecutor(3) as ex: S = dict(zip([k for k, _ in L], ex.map(sha, [p for _, p in L])))
    print(f"hashed {len(S)} files, {sum(p.stat().st_size for _, p in L)/1e9:.1f} GB, {time.time()-t:.0f}s", flush=True)
    if a.write:
        F.mkdir(parents=True, exist_ok=True); SUMS.write_text("".join(f"{v}  {k}\n" for k, v in S.items())); SPL.write_text(json.dumps(splits(), indent=1, ensure_ascii=False)); print("wrote", SUMS, SPL)
    elif a.add:
        with open(SUMS, "a") as f: f.writelines(f"{v}  {k}\n" for k, v in S.items())
        SPL.write_text(json.dumps(splits(), indent=1, ensure_ascii=False)); print("added", *S, sep="\n  ")
    else:
        old = {k: v for v, k in (l.rstrip("\n").split("  ", 1) for l in open(SUMS)) if a.only in k}; bad = [("MISSING", k) for k in old if k not in S] + [("UNLISTED", k) for k in S if k not in old] + [("CHANGED", k) for k in S if k in old and old[k] != S[k]]
        for b in bad: print(*b)
        print("FAILED" if bad else f"OK: {len(S)} files match"); sys.exit(bool(bad))
