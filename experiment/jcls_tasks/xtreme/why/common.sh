# Sourced by every why/*.sh driver. Paths, env, and the own-checkpoint cleanup logger.
S=/home/tudao/jepa-humor/experiment/master_xlm/sinoxenic        # pretrain_x.py, ft_mlqa.py, src/ (experiment copy, PYTHONPATH)
X=/home/tudao/jepa-humor/experiment/jcls_tasks/xtreme           # xtreme_ft.py, results/
W=$X/why                                                        # these experiments: logs/, res/, data/
CK=/tmp/tudao/jcls_tasks/ck_why                                 # OUR checkpoints for these tests only (deleted when each test is done)
PY=/home/tudao/miniconda3/bin/python
export HF_HOME=/tmp/tudao/hf_home HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
TYM=$X/results/xt_qa_tyC4m8_te/pretrain.json     # TyDiQA MCM content-word mask (EMA .998, tydiqa_qovC)
TYR=$X/results/xt_qarx_tyC4m8_te/pretrain.json   # TyDiQA MCM random, same rows
MQM=$X/results/xt_qa_cpo998_te/pretrain.json     # MLQA MCM cognate mask (EMA .998, mlqa_pairs_dense_1way)
MQR=$X/results/xt_qarx_cpo998_te/pretrain.json   # MLQA MCM random, same rows
ENC_TYM=/tmp/tudao/jcls_tasks/ck_xtreme/xt_qa_tyC4m8_te/encoder; ENC_TYR=$CK/ty_rand/encoder
ENC_MQM=/tmp/tudao/jcls_tasks/ck_xtreme/xt_qa_cpo998_te/encoder; ENC_MQR=/tmp/tudao/jcls_tasks/ck_xtreme/xt_qarx_cpo998_te/encoder
mkdir -p $W/logs $W/res $CK
# args <pretrain.json> key=value ...  -> pretrain_x.py command line (the saved recipe with only the given keys changed)
args() { $PY - "$@" <<'PYE'
import json, sys
a = json.load(open(sys.argv[1]))["args"]
for kv in sys.argv[2:]: k, v = kv.split("=", 1); a[k] = v
print(" ".join(f"--{k} {v}" if v != "" else f"--{k} ''" for k, v in a.items() if v is not None))
PYE
}
# pretrain <gpu> <log> <pretrain.json> key=value ...   (seed 42 comes from the saved args)
pretrain() { g=$1; lg=$2; shift 2; A=$(args "$@"); ( cd $S && eval CUDA_VISIBLE_DEVICES=$g env PYTHONPATH=$S/src timeout ${PT_TIMEOUT:-4h} $PY -u pretrain_x.py $A > $lg 2>&1 < /dev/null ); }
# rmck <dir> <note>: delete one of OUR checkpoints and log it (never anything outside $CK)
rmck() { case "$1" in $CK/*) [ -d "$1" ] && rm -rf "$1" && echo "$(TZ=America/New_York date '+%F %H:%M') deleted own ${1#/tmp/tudao/jcls_tasks/} ($2)" >> $X/logs/ck_cleanup.log;; *) echo "refusing to delete $1 (outside $CK)";; esac; }
