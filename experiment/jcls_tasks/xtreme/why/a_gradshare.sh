#!/bin/bash
# TEST A (WHY_EXPERIMENTS.md): is the prediction ("predict the teacher's gist") term what trains the encoder, or the side terms?
# Short re-runs of the 4 MCM recipes (TyDiQA mask/rand, MLQA mask/rand) on a 6,400-row random sample (seed 42), 1 epoch = 200 steps,
# with the existing gated --grad_share 10: per-term gradient norms (inv = prediction, std, cov, knn) on the student encoder.
# Full-length trajectories for the TyDiQA mask arm come from test H (--grad_share 500 there). Checkpoints deleted at once.
# Usage: bash a_gradshare.sh <gpu>     Output: why/logs/a_<arm>.log -> python a_parse.py -> why/res/a_gradshare.json
source /home/tudao/jepa-humor/experiment/jcls_tasks/xtreme/why/common.sh; G=${1:-1}
mkdir -p $W/data
$PY - <<'PYE'
import json, random
for k, src in (("ty", "/tmp/tudao/jcls_tasks/task_cog/tydiqa_qovC/xtreme_cog.jsonl"), ("mq", "/tmp/tudao/jcls_tasks/task_cog/mlqa_pairs_dense_1way/xtreme_cog.jsonl")):
    rows = open(src).readlines(); random.Random(42).shuffle(rows)
    open(f"/home/tudao/jepa-humor/experiment/jcls_tasks/xtreme/why/data/{k}_a6400.jsonl", "w").writelines(rows[:6400])
PYE
for arm in tym tyr mqm mqr; do
  case $arm in tym) J=$TYM; D=ty;; tyr) J=$TYR; D=ty;; mqm) J=$MQM; D=mq;; mqr) J=$MQR; D=mq;; esac
  [ -f $W/logs/a_$arm.log ] && grep -q "^saved" $W/logs/a_$arm.log && continue
  pretrain $G $W/logs/a_$arm.log $J data=$W/data/${D}_a6400.jsonl out=$CK/a_$arm epochs=1 grad_share=10
  rmck $CK/a_$arm "WHY test A grad share"
done
$PY $W/a_parse.py && echo DONE > $W/logs/A_DONE
