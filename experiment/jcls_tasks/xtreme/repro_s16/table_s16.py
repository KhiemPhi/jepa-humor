"""Table 16.1 of REPORT_glue_beir_rankify.md: median over FT seeds 42-46 per cell + Tatoeba/BUCC mean_L7.
Default: original results (results/<arm>, why/res/<arm>, results/<arm>.retrieval.json). REPRO=1: the script.md rerun
(repro_s16/results/<arm>, results/repro_<arm>.retrieval.json)."""
import json, glob, os, numpy as np
X="/home/tudao/jepa-humor/experiment/jcls_tasks/xtreme"
COLS=[("PAWS-X","pawsx","pawsx"),("TyDiQA","tydiqa","tydiqa"),("MLQA","squad","mlqa"),("XQuAD","squad","xquad"),("PAN-X","panx","panx"),("XNLI","xnli","xnli"),("UD-POS","udpos","udpos")]
ROWS={
"Base (xlm-roberta-base)":["xt_base_xlmr"]*7,
"MLM random (15%)":["xt_mlm_pw15","xt_mlm_tyR15","xt_mlm_cpoR15","xt_mlm_cpoR15","xt_mlm_px15","xt_mlm_xn15","xt_mlm_udR15e4"],
"MLM random, 2x steps":["m2_pw","m2_ty","m2_mq","m2_mq","m2_px","m2_xn","m2_ud"],
"MLM with the task mask":["xt_mlm_pwO","xt_mlm_tyC4","xt_mlm_cpo_mq","xt_mlm_cpo_mq","xt_mlm_pxK","xt_mlm_xnXE",None],
"MCM random":["xt_pwRE3_te","xt_qarx_tyC4m8_te","xt_qarx_cpo998_te","xt_qarx_cpo_te","xt_pxKR95_te",None,"u_ud_r15"],
"MCM with the task mask":["xt_pwOE3_te","xt_qa_tyC4m8_te","xt_qa_cpo998_te","xt_qa_cpo_te","xt_pxK95_te","j_xn_cls","u_ud_r15"],
"MCM, no teacher mask":["f_pw_nomask","f_ty_nomask","f_mq_nomask","f_xq_nomask","f_px_nomask",None,"xt_xvCk600e4E5_te"],
"Contrastive":["c_pw_ctr","c_ty_ctr","c_mq_ctr","c_mq_ctr","c_px_ctr","c_xn_ctr","c_ud_ctr"],
"Contrastive + MLM":["c_pw_ctrmlm","c_ty_ctrmlm","c_mq_ctrmlm","c_mq_ctrmlm","c_px_ctrmlm","c_xn_ctrmlm","c_ud_ctrmlm"],
"Token-target twin (not MCM)":["j_pw_tok","j_ty_tok","j_mq_tok","j_xq_tok","j_px_tok","x_xn_mask","j_ud_tok"]}
RET={"Base (xlm-roberta-base)":"xt_base_xlmr","MLM random (15%)":"xt_mlm_x2enR15_r180k","MLM random, 2x steps":"why_m2_x2r","MCM random":"why_r_x2_r15","MCM with the task mask":"why_r_x2_r15","MCM, no teacher mask":"xt_xv9999_r180k","Contrastive":"why_c_x2_ctr","Contrastive + MLM":"why_c_x2_ctrmlm","Token-target twin (not MCM)":"why_j_x2_tok"}
REPRO = os.environ.get("REPRO") == "1"
def d_(a):
    for d in ((f"{X}/repro_s16/results/{a}",) if REPRO else (f"{X}/results/{a}", f"{X}/why/res/{a}")):
        if os.path.isdir(d): return d
print("| Model | "+" | ".join(c[0] for c in COLS)+" | Tatoeba | BUCC |\n|"+"---|"*10)
for r,arms in ROWS.items():
    out=[]
    for (c,pre,key),a in zip(COLS,arms):
        if not a: out.append("—"); continue
        v=[json.load(open(f))["avg"][key] for f in sorted(glob.glob(f"{d_(a)}/{pre}_s4[2-6].json"))]
        out.append(f"{np.median(v):.2f}"+("" if len(v)==5 else f" ({len(v)} seeds)"))
    ra=RET.get(r)
    if ra:
        n = ra[4:] if ra.startswith("why_") else ra
        j=json.load(open(f"{X}/results/repro_{n}.retrieval.json" if REPRO else f"{X}/results/{ra}.retrieval.json")); out+= [f"{j['tatoeba']['mean_L7']['avg']:.2f}", f"{j['bucc']['mean_L7']['avg']:.2f}"]
    else: out+=["—","—"]
    print(f"| {r} | "+" | ".join(out)+" |")
