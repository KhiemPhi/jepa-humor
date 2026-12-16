#!/usr/bin/env bash
# Wait for a detached launch to end, then archive everything except model weights.   Usage: archive.sh [--now]
set -uo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); RUNS=${RUNS:-$HOME/research/runs/exp001}; PY=${PY:-$HOME/venvs/research/bin/python}; PID=$(cat "$RUNS/launch.pid"); G="$RUNS/gpu.csv"
[[ ${1:-} == --now ]] || while kill -0 "$PID" 2>/dev/null; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv,noheader >> "$G"; sleep 60; done
N=$(ls "$RUNS"/m{lm,cm}/ft/selection_s4?.json 2>/dev/null | wc -l); S=$([[ $N == 10 ]] && echo complete || echo "INCOMPLETE-$N-of-10")
mkdir -p "$HOME/research/backup" "$RUNS/meta"; cp "$REPO"/exp001/config.json "$REPO"/exp001/frozen/*.json "$RUNS/meta/"; git -C "$REPO" rev-parse HEAD > "$RUNS/meta/git_commit.txt"; "$PY" -m pip freeze > "$RUNS/meta/pip_freeze.txt" 2>/dev/null
(cd "$RUNS" && find . -name "*.safetensors" -exec sha256sum {} + > meta/encoder_sha256.txt); [[ $N == 10 ]] && "$PY" -I "$REPO/exp001/evaluate.py" compare --runs "$RUNS" > "$RUNS/meta/compare_selection.txt"
O="$HOME/research/backup/exp001-pilot-$S-$(date +%Y%m%d-%H%M).tar.gz"; tar -C "$(dirname "$RUNS")" --exclude=encoder --exclude='ckpt.*' --exclude=gpu.lock -czf "$O" "$(basename "$RUNS")" && sha256sum "$O" > "$O.sha256"; echo "archived: $O ($S)"
