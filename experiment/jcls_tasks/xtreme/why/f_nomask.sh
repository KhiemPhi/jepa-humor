#!/bin/bash
# TEST F (WHY_EXPERIMENTS.md): mask-off teacher control, TyDiQA. The MCM content-word recipe (xt_qa_tyC4m8_te pretrain.json) with only
# --cog_keep 0.0 (existing gated flag): every stored span is dropped, so the EMA teacher sees the CLEAN row; rows, steps, EMA, seed unchanged.
# Then TyDiQA FT seeds 42-46 (fixed protocol). Checkpoint deleted at the end. Read by fgh_summary.py.
# Usage: bash f_nomask.sh <gpu>      Output: why/res/f_ty_nomask/{pretrain.json, tydiqa_s*.json}
source /home/tudao/jepa-humor/experiment/jcls_tasks/xtreme/why/common.sh; G=${1:-1}; N=f_ty_nomask; O=$CK/$N; mkdir -p $W/res/$N
if [ ! -f $O/encoder/config.json ]; then pretrain $G $W/logs/pre_$N.log $TYM out=$O cog_keep=0.0; cp $O/pretrain.json $W/res/$N/; fi
[ -f $O/encoder/config.json ] || { echo FAILED > $W/logs/F_FAILED; exit 1; }
for s in 42 43 44 45 46; do [ -f $W/res/$N/tydiqa_s$s.json ] && continue
  ( cd $X/.. && CUDA_VISIBLE_DEVICES=$G $PY -u xtreme/xtreme_ft.py --task tydiqa --model $O/encoder --seed $s --out $W/res/$N/tydiqa_s$s.json \
      > $W/logs/ft_${N}_s$s.log 2>&1 < /dev/null ); done
rmck $O "WHY test F no-mask teacher"; echo DONE > $W/logs/F_DONE
