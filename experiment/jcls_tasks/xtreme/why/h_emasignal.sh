#!/bin/bash
# TEST H (WHY_EXPERIMENTS.md): why only EMA .998? Re-run the TyDiQA MCM content-word recipe at EMA .995 / .998 / .999 / .9999 (the EMAs whose
# TyDiQA mask gaps are known: -1.62 / +1.34 / +0.53 / -1.43) with the new gated read-only --log_tsig 100 (teacher signal on a fixed
# 64-row probe batch) and the existing --grad_share 500 (test A over the whole run). No fine-tuning; each checkpoint deleted at once.
# --log_tsig should not change training (no_grad, eval mode = no dropout rng draws); check: the .998 run should repeat the original losses.
# Usage: bash h_emasignal.sh <gpu> [<gpu> ...]  (runs are spread over the GPUs given)   Output: why/logs/h_e*.log -> h_parse.py
source /home/tudao/jepa-humor/experiment/jcls_tasks/xtreme/why/common.sh; if [ $# -eq 0 ]; then GS=(1 4); else GS=("$@"); fi
run() { g=$1; e=$2; N=h_e${e#0.}; [ -f $W/logs/$N.log ] && grep -q "^saved" $W/logs/$N.log && return
  pretrain $g $W/logs/$N.log $TYM out=$CK/$N ema_const=$e log_tsig=100 grad_share=500; rmck $CK/$N "WHY test H EMA $e"; }
i=0; for e in 0.998 0.995 0.999 0.9999; do ( run ${GS[$((i % ${#GS[@]}))]} $e ) & i=$((i + 1)); sleep 300; done; wait
cd $W && $PY h_parse.py && $PY a_parse.py && echo DONE > logs/H_DONE
