#!/usr/bin/env bash
# Experiment 001 launcher (single L4). Every command can be rerun: finished work is skipped, interrupted pretraining resumes.
#   launch.sh verify               check the frozen corpus, model, code and versions
#   launch.sh smoke                100-step test of both arms
#   launch.sh pretrain mlm|mcm     one pretraining arm          launch.sh finetune mlm|mcm   5 fine-tuning seeds, selection set
#   launch.sh pair                 both arms, then compare      launch.sh compare            print the selection-set result
#   launch.sh test                 locked test, once; refused until all selection results exist
#   launch.sh start CMD [ARGS]     the same, detached           launch.sh status | stop      stop saves a checkpoint
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); PY=${PY:-$HOME/venvs/research/bin/python}; RUNS=${RUNS:-$HOME/research/runs/exp001}
export HF_HOME=${HF_HOME:-$HOME/research/cache/huggingface} HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$RUNS"; SELF="$REPO/exp001/launch.sh"; py() { "$PY" -I "$REPO/exp001/$1.py" "${@:2}"; }
arm() { [[ ${1:-} =~ ^(mlm|mcm|mlm15)$ ]] || { echo "arm must be mlm, mcm or mlm15"; exit 2; }; mkdir -p "$RUNS/$1/ft"; }
gpu() { exec 9>"$RUNS/gpu.lock"; flock -n 9 || { echo "another Experiment 001 job is running"; exit 3; }; py freeze --verify; }
pre() { arm "$1"; "$PY" -I "$REPO/exp001/train.py" --arm "$1" --out "$RUNS/$1" >> "$RUNS/$1/pretrain.log" 2>&1 & child=$!   # direct child, so signals reach the trainer; it also holds the GPU lock
  trap 'kill -TERM $child 2>/dev/null || true; while kill -0 $child 2>/dev/null; do wait $child || true; done; echo "pretraining $1 stopped"; exit 75' TERM INT; wait $child; trap - TERM INT; tail -1 "$RUNS/$1/pretrain.log"; }
ft() { arm "$1"; [[ -f $RUNS/$1/pretrain.json ]] || { echo "pretrain $1 first"; exit 4; }; for s in 42 43 44 45 46; do py evaluate run --encoder "$RUNS/$1/encoder" --out "$RUNS/$1/ft/$2_s$s.json" --seed $s --split "$2" "${@:3}" 2>&1 | tee -a "$RUNS/$1/ft/$2_s$s.log" | tail -1; done; }
case ${1:-} in
  verify) py freeze --verify ;;
  smoke) gpu; py smoke ;;
  pretrain) gpu; pre "${2:-}" ;;
  finetune) gpu; ft "${2:-}" selection ;;
  pair) gpu; pre mlm; pre mcm; ft mlm selection; ft mcm selection; py evaluate compare --runs "$RUNS" ;;
  compare) py evaluate compare --runs "$RUNS" ;;
  test) gpu; ft mlm test --unlock-test; ft mcm test --unlock-test; py evaluate compare --runs "$RUNS" --split test ;;
  start) shift; setsid nohup bash "$SELF" "$@" >> "$RUNS/launch.log" 2>&1 < /dev/null & echo $! > "$RUNS/launch.pid"; echo "started, pid $(cat "$RUNS/launch.pid"), log $RUNS/launch.log" ;;
  status) tail -n 3 "$RUNS"/launch.log "$RUNS"/*/pretrain.log 2>/dev/null || true; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader ;;
  stop) kill -TERM -- "-$(cat "$RUNS/launch.pid")" &&   # whole process group of "start"
        echo "stopping; a checkpoint is saved if pretraining was running" ;;
  *) sed -n '2,9p' "$SELF"; exit 2 ;;
esac
