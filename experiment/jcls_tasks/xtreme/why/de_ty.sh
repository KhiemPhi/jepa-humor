#!/bin/bash
# TESTS D + E, TyDiQA (WHY_EXPERIMENTS.md): fine-tune the MCM mask / MCM random encoders (xtreme_ft.py tydiqa, seeds 42-46, the fixed
# protocol) with the existing gated --save_model, score each FT model under the deletion conditions (why_ty_ablate.py), delete it at once.
# The intact score re-checks the reported medians (same FT seeds -> same numbers). Then de_ty_where.py.
# Usage: bash de_ty.sh <gpu_mask> <gpu_rand>      Output: why/res/ty_ft/<arm>_s*.json, why/res/ty_abl/<arm>_s*.json, why/res/de_ty.json
source /home/tudao/jepa-humor/experiment/jcls_tasks/xtreme/why/common.sh; GM=${1:-1}; GR=${2:-4}
[ -f $ENC_TYR/config.json ] || { echo "missing $ENC_TYR"; exit 1; }
mkdir -p $W/res/ty_ft
arm() { g=$1; a=$2; enc=$3
  for s in 42 43 44 45 46; do M=$CK/de_ty_${a}_s$s
    [ -f $W/res/ty_abl/${a}_s$s.json ] && continue
    ( cd $X/.. && CUDA_VISIBLE_DEVICES=$g $PY -u xtreme/xtreme_ft.py --task tydiqa --model $enc --seed $s --out $W/res/ty_ft/${a}_s$s.json \
        --save_model $M > $W/logs/de_ty_ft_${a}_s$s.log 2>&1 < /dev/null )
    ( cd $W && CUDA_VISIBLE_DEVICES=$g $PY why_ty_ablate.py $M $a $s >> logs/de_ty_abl.log 2>&1 < /dev/null )
    rmck $M "WHY test D/E TyDiQA FT model"
  done; }
( arm $GM mask $ENC_TYM ) & sleep 60; ( arm $GR rand $ENC_TYR ) & wait
cd $W && $PY de_ty_where.py && echo DONE > logs/DE_TY_DONE
