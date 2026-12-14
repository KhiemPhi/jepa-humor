#!/bin/bash
# TESTS B + C (WHY_EXPERIMENTS.md): inference-only probes of the saved student encoders (base / MCM random / MCM mask) on held-out rows.
# Usage: bash bc_probe.sh <gpu>     Output: why/res/bc_ty.json, why/res/bc_mq.json, logs/bc_*.log
source /home/tudao/jepa-humor/experiment/jcls_tasks/xtreme/why/common.sh; G=${1:-1}
[ -f $ENC_TYR/config.json ] || { echo "missing $ENC_TYR (TyDiQA random encoder copy)"; exit 1; }
cd $W; [ -f data/ty_dev_rows.jsonl ] && [ -f data/mq_xnli_rows.jsonl ] || $PY build_heldout.py
for p in mq ty; do CUDA_VISIBLE_DEVICES=$G $PY -u bc_probe.py $p > logs/bc_$p.log 2>&1 < /dev/null; done
echo DONE > logs/BC_DONE
