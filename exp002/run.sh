#!/usr/bin/env bash
# Experiment 002 launcher. Uses the frozen exp001 evaluator unchanged; never touches the locked test.
#   run.sh base                 EXP002-A: plain XLM-R, 5 fine-tuning seeds, selection set
#   run.sh finetune NAME        the same for runs/exp002/NAME/encoder
#   run.sh train VARIANT [ARGS] mlm15dyn (EXP002-B) or mcm_probe (Phase 2), see patched_train.py
#   run.sh chain                mlm15dyn, its fine-tunes, then the instrumented mcm_probe to step 4000
#   run.sh start CMD [ARGS]     detached; log in runs/exp002/launch.log
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); PY=$HOME/venvs/research/bin/python; RUNS=$HOME/research/runs/exp002
export HF_HOME=$HOME/research/cache/huggingface HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
gpu() { exec 9>"$HOME/research/runs/exp001/gpu.lock"; flock -n 9 || { echo "another GPU job is running"; exit 3; }; "$PY" -I "$REPO/exp001/freeze.py" --verify; }   # same lock as exp001
ft() { mkdir -p "$RUNS/$1/ft"; for s in 42 43 44 45 46; do "$PY" -I "$REPO/exp001/evaluate.py" run --encoder "$2" --out "$RUNS/$1/ft/selection_s$s.json" --seed $s --split selection 2>&1 | tee -a "$RUNS/$1/ft/selection_s$s.log" | tail -1; done; }
tr() { mkdir -p "$RUNS/$1"; "$PY" -I "$REPO/exp002/patched_train.py" --variant "$1" --out "$RUNS/$1" "${@:2}" 2>&1 | tee -a "$RUNS/$1/pretrain.log" | tail -1; }
case ${1:-} in
  base) gpu; ft base base ;;
  finetune) gpu; ft "$2" "$RUNS/$2/encoder" ;;
  train) gpu; tr "${@:2}" ;;
  chain) gpu; tr mlm15dyn; ft mlm15dyn "$RUNS/mlm15dyn/encoder"; tr mcm_probe --stop-after 4000 --ckpt-every 100000 ;;
  start) shift; setsid nohup bash "$REPO/exp002/run.sh" "$@" >> "$RUNS/launch.log" 2>&1 < /dev/null & echo $! > "$RUNS/launch.pid"; echo "started, pid $(cat "$RUNS/launch.pid")" ;;
  *) sed -n '2,8p' "$0"; exit 2 ;;
esac
