#!/bin/bash
# TESTS D + E, MLQA (WHY_EXPERIMENTS.md): G-XLT fine-tune (ft_mlqa.py, SQuAD-en 2 ep, seeds 42-46 = the LaTeX-table recipe) of the MCM
# cognate-mask and MCM random encoders, with the existing gated --save_model; score each FT model under cognate deletion
# (why_mq_ablate.py, 8 cognate-pair cells); delete it at once. Then de_mq_where.py.
# Usage: bash de_mq.sh <gpu_mask> <gpu_rand>     Output: why/res/mq_gxlt/<arm>_s*.json, why/res/mq_abl/<arm>_s*.json, why/res/de_mq.json
source /home/tudao/jepa-humor/experiment/jcls_tasks/xtreme/why/common.sh; GM=${1:-1}; GR=${2:-4}
mkdir -p $W/res/mq_gxlt
arm() { g=$1; a=$2; enc=$3
  for s in 42 43 44 45 46; do M=$CK/de_mq_${a}_s$s
    [ -f $W/res/mq_abl/${a}_s$s.json ] && continue
    ( cd $S && CUDA_VISIBLE_DEVICES=$g $PY -u ft_mlqa.py --model $enc --seed $s --out $W/res/mq_gxlt/${a}_s$s.json --save_model $M \
        > $W/logs/de_mq_ft_${a}_s$s.log 2>&1 < /dev/null )
    ( cd $W && CUDA_VISIBLE_DEVICES=$g $PY why_mq_ablate.py $M $a $s >> logs/de_mq_abl.log 2>&1 < /dev/null )
    rmck $M "WHY test D/E MLQA FT model"
  done; }
( arm $GM mask $ENC_MQM ) & sleep 60; ( arm $GR rand $ENC_MQR ) & wait
cd $W && $PY de_mq_where.py && echo DONE > logs/DE_MQ_DONE
