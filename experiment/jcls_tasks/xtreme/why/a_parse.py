"""Parse test A (and the --grad_share lines of test H) logs: per-term gradient norms on the student encoder.
share_inv = |g_inv| / (|g_inv| + |g_std| + |g_cov| + |g_knn|)  (norm share; the terms are not orthogonal, cos(inv,knn) is printed too).
PRE-REGISTERED: the prediction story holds for an arm if its median share_inv >= 0.10 (for every arm); < 0.10 -> the side terms drive learning.
Output: why/res/a_gradshare.json"""
import json, re, glob, os, numpy as np
W = os.path.dirname(os.path.abspath(__file__)); out = {}
for f in sorted(glob.glob(f"{W}/logs/a_*.log") + glob.glob(f"{W}/logs/h_*.log")):
    sh, cs = [], []
    for l in open(f):
        if not l.startswith("gradnorm"): continue
        g = eval(re.search(r"gradnorm (\{.*?\})", l).group(1)); c = re.search(r"cos\(inv,knn\) (\S+)", l)
        tot = sum(g.get(k, 0.0) for k in ("inv", "std", "cov", "knn"))
        if tot > 0: sh.append(g.get("inv", 0.0) / tot)
        if c and c.group(1) != "nan": cs.append(float(c.group(1)))
    if not sh: continue
    n = len(sh); arm = os.path.basename(f)[:-4]
    out[arm] = dict(n_logs=n, share_inv_median=float(np.median(sh)), share_inv_first_third=float(np.median(sh[:max(1, n // 3)])),
                    share_inv_last_third=float(np.median(sh[-max(1, n // 3):])), cos_inv_knn_median=float(np.median(cs)) if cs else None,
                    passes=bool(np.median(sh) >= 0.10))
    print(arm, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[arm].items()}))
json.dump(out, open(f"{W}/res/a_gradshare.json", "w"), indent=1)
