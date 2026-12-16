# Experiment 002: baselines and MCM stability

**Status, 2026-12-16: partial.** Plain XLM-R is scored. Standard 15% MLM and the instrumented MCM run are still running, so the files in `reports/exp002_*` cover three arms only.

| File | What it does |
|---|---|
| `run.sh` | Launcher, one GPU job at a time, same lock as Experiment 001 |
| `patched_train.py` | Runs the frozen `exp001/train.py` with small asserted in-memory changes |
| `probe.py` | Read-only measurements for the MCM stability audit |
| `analyze.py` | Rescores saved predictions and compares arms with a paired bootstrap over articles |
| `registry.py` | Rebuilds `reports/EXPERIMENT_REGISTRY.json` |

The frozen `mlm15` arm reuses one random mask per row for all epochs. The `mlm15dyn` variant redraws it each epoch, as conventional MLM does.

All scores are on `selection.jsonl`. The locked test has not been scored.
