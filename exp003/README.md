# Experiment 003: independent pretraining replication

Rules, definitions and decisions: [`PROTOCOL.md`](PROTOCOL.md).

| File | What it does |
|---|---|
| `train_seed.py` | Runs the frozen `exp001/train.py` with a chosen pretraining seed; also holds the two MCM controls |
| `monitor.py` | Full-run MCM monitoring: every step, plus 256 fixed rows every 25 steps to step 1,000 and every 100 after |
| `run.sh` | Launcher, one GPU job at a time. Checks the corpus and code hashes first |
| `smoke.py` | Smoke tests, results in `frozen/smoke_report.json` |
| `build_confirm.py` | Built the confirmation set, `frozen/confirm_report.json` |
| `analyze.py` | Results with the three kinds of uncertainty kept apart, and the collapse check |

Runs go to `~/research/runs/exp003/<variant>-s<seed>/`. MCM snapshots: student, teacher and predictor at steps 250, 500 and 1,000; student only at 2,500 and 5,000 (half precision).

There are no mid-run checkpoints, because they need 4 to 9 GB. An interrupted pretraining run restarts from step 0 unless it was stopped with SIGTERM, which saves one.

## Running the controls on another GPU

1. Clone this branch to `~/research/repos/jepa-humor` and create `~/venvs/research` with the versions in `exp001/frozen/manifest.json`.
2. Copy `~/research/datasets/jepa-humor/exp001/` (59 MB), the two source files named in that manifest (110 MB), and the XLM-R and `google/xtreme` caches under `~/research/cache/huggingface/`.
3. Run `bash exp003/run.sh start controls 43`. It stops if any hash or library version differs. The driver version is also checked, so a different GPU image will be reported as a difference.

Needs about 13 GB of GPU memory and 10 GB of free disk. Do not copy `exp003/confirm.jsonl`: it is not needed.
