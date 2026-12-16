"""TEST H analysis: teacher signal vs EMA (logs from h_emasignal.sh, lines "tsig <step> {...}").
Per run, over logs after step 0:
  sig_mask = 1 - cos(teacher CLS of the masked row, teacher CLS of the clean row)  -> how much the mask shows in the teacher's gist
  sig_rand = same with the randx twin mask;  spec = sig_mask - sig_rand (mask-specific part)
  drift    = 1 - cos(teacher masked CLS now, 100 steps ago)                        -> how fast the target moves
  R_spec   = mean(spec) / mean(drift)  (PRIMARY: mask-specific signal per unit of target motion); pred_gap = cos(p, t_mask) - cos(p, t_clean)
Known TyDiQA mask - random gaps at these EMAs (TYDIQA_BEST.md; .998 random twin = qovS rows): .9999 -1.43 | .999 +0.53 | .998 +1.34 | .995 -1.62.
PRE-REGISTERED: the teacher-signal story holds if R_spec is highest at .998 AND Spearman(R_spec, known gap) >= 0.8 over all EMAs run.
Usage: python h_parse.py ty|mq   (mq: logs h_mq_e*.log, EMAs .997/.9975/.998/.9985/.999)
Output: why/res/h_emasignal.json"""
import json, re, glob, os, sys, numpy as np
from scipy.stats import spearmanr
W = os.path.dirname(os.path.abspath(__file__)); TASK = sys.argv[1] if len(sys.argv) > 1 else "ty"; out = {}
# known mask - random gaps by EMA. ty: TYDIQA_BEST.md (random twin on qovS). mq: MLQA XTREME medians (SUMMARY.md H281-H283; .997/.9975/.9985 n=3)
GAP = {"ty": {0.9999: -1.43, 0.999: 0.53, 0.998: 1.34, 0.995: -1.62}, "mq": {0.997: -0.13, 0.9975: 0.55, 0.998: 1.02, 0.9985: 0.54, 0.999: 0.72}}[TASK]
PAT = {"ty": r"h_e(\d+)\.log$", "mq": r"h_mq_e(\d+)\.log$"}[TASK]
for f in sorted(glob.glob(f"{W}/logs/" + ("h_e*.log" if TASK == "ty" else "h_mq_e*.log"))):
    e = float("0." + re.search(PAT, f).group(1)); T = []
    for l in open(f):
        m = re.match(r"tsig (\d+) (\{.*\})", l)
        if m and int(m.group(1)) > 0: T.append(json.loads(m.group(2).replace("NaN", "null")))
    if not T: continue
    g = lambda k: np.array([t[k] for t in T if t.get(k) is not None], float)
    sm, sr, dr = g("sig_mask"), g("sig_rand"), g("drift")
    out[e] = dict(n_logs=len(T), sig_mask=float(sm.mean()), sig_rand=float(sr.mean()), spec=float((sm - sr).mean()), drift=float(dr.mean()),
                  R=float(sm.mean() / dr.mean()), R_spec=float((sm - sr).mean() / dr.mean()), pred_gap=float(g("pred_gap").mean()),
                  pred_cos=float(g("pred_cos").mean()), known_gap=GAP.get(e))
    print(e, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in out[e].items()}))
ok = [e for e in out if out[e]["known_gap"] is not None]
verdict = None
if len(ok) >= 3:
    rho = float(spearmanr([out[e]["R_spec"] for e in ok], [out[e]["known_gap"] for e in ok]).correlation)
    peak = max(ok, key=lambda e: out[e]["R_spec"])
    verdict = dict(spearman=rho, peak_ema=peak, holds=bool(peak == 0.998 and rho >= 0.8 and len(ok) == len(GAP)))
print("VERDICT", verdict)
json.dump(dict(runs={str(k): v for k, v in out.items()}, verdict=verdict), open(f"{W}/res/h_emasignal" + ("" if TASK == "ty" else "_mq") + ".json", "w"), indent=1)
