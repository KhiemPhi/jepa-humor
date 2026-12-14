#!/bin/bash
# TEST G (WHY_EXPERIMENTS.md): dose-response, TyDiQA. The MCM content-word recipe with the new gated --mix_randx p: a fixed p share of rows
# get the randx twin spans instead of the content-word spans (same rng as the random arm). Endpoints already exist:
# p = 0 -> xt_qa_tyC4m8_te (mask arm), p = 1 -> xt_qarx_tyC4m8_te (random arm, same rows). New doses p = 0.67 and 0.33, FT seeds 42-46.
# Usage: bash g_dose.sh <gpu_a> <gpu_b>     Output: why/res/g_mix{33,67}/{pretrain.json, tydiqa_s*.json}
source /home/tudao/jepa-humor/experiment/jcls_tasks/xtreme/why/common.sh; GA=${1:-1}; GB=${2:-4}
dose() { g=$1; p=$2; N=g_mix$3; O=$CK/$N; mkdir -p $W/res/$N
  if [ ! -f $O/encoder/config.json ]; then pretrain $g $W/logs/pre_$N.log $TYM out=$O mix_randx=$p; cp $O/pretrain.json $W/res/$N/; fi
  [ -f $O/encoder/config.json ] || { echo "$N FAILED" >> $W/logs/G_FAILED; return; }
  for s in 42 43 44 45 46; do [ -f $W/res/$N/tydiqa_s$s.json ] && continue
    ( cd $X/.. && CUDA_VISIBLE_DEVICES=$g $PY -u xtreme/xtreme_ft.py --task tydiqa --model $O/encoder --seed $s --out $W/res/$N/tydiqa_s$s.json \
        > $W/logs/ft_${N}_s$s.log 2>&1 < /dev/null ); done
  rmck $O "WHY test G dose $p"; }
( dose $GA 0.67 33 ) & sleep 300; ( dose $GB 0.33 67 ) & wait   # g_mix33 = 33% content-word rows (p_rand .67); g_mix67 = 67% (p_rand .33)
echo DONE > $W/logs/G_DONE
