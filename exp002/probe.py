"""Read-only measurements for the MCM stability audit. Draws no random numbers and never changes weights, so the trajectory must equal Experiment 001's.
steps.jsonl: every step. probe.jsonl: every 100 steps (plus early ones), on 288 fixed pretraining rows (32 per language), dropout off.
Loss scale: inv = 768000 * smooth_l1 on unit vectors in 768-d = 500*|p-t|^2 = 1000*(1-cos)."""
import json, random
import torch, torch.nn.functional as F
from jepa_humor import jepa as J
J.LOG_PARTS = True; M = None; D = {}; SNAP = (500, 2500, 4000)
norm = lambda p: float(torch.sqrt(sum((x.detach().float() ** 2).sum() for x in p)))
def spec(z):
    z = z.float(); u = F.normalize(z, dim=-1); n = len(u); c = u - u.mean(0); ev = torch.linalg.svdvals(c) ** 2 / (n - 1); q = ev / ev.sum(); cosm = (u @ u.T); r = z.std(0)
    return dict(norm=float(z.norm(dim=-1).mean()), norm_sd=float(z.norm(dim=-1).std()), mean_cos=float((cosm.sum() - n) / (n * (n - 1))), var=float(ev.sum()), erank=float(torch.exp(-(q * torch.log(q + 1e-12)).sum())), prank=float(1 / (q ** 2).sum()),
                top1=float(q[0]), top10=float(q[:10].sum()), dim_sd_min=float(r.min()), dim_sd_med=float(r.median()), dim_sd_max=float(r.max()), offdiag_cov=float(((c.T @ c / (n - 1)) ** 2).sum() - ((c ** 2).sum(0) / (n - 1)).pow(2).sum()), eig=[float(x) for x in ev[:40]])
def fit(p, t):   # how much of the target is predicted beyond its batch mean
    p, t = F.normalize(p.float(), dim=-1), F.normalize(t.float(), dim=-1); e = ((p - t) ** 2).sum(-1); b = ((t - t.mean(0)) ** 2).sum(-1)
    return dict(inv=float(500 * e.mean()), mean_only=float(500 * b.mean()), fvu=float(e.mean() / b.mean()), top1=float(((p @ t.T).argmax(1) == torch.arange(len(p), device=p.device)).float().mean())), e
def start(model, rows, ds, collate, out, tok):
    global M; M = model; D.update(out=out, rows=rows, sf=open(out / "steps.jsonl", "a"), pf=open(out / "probe.jsonl", "a"), tok=tok, th0=[p.detach().clone() for p in model.encoder.parameters()], cls=None)
    r = random.Random(0); by = {}
    for i, x in enumerate(rows): by.setdefault(x["lang"], []).append(i)
    D["pidx"] = [i for l in sorted(by) for i in r.sample(by[l], min(32, len(by[l])))]; D["plang"] = [rows[i]["lang"] for i in D["pidx"]]
    D["pb"] = [collate([ds[i] for i in D["pidx"][k:k + 32]])[:3] for k in range(0, len(D["pidx"]), 32)]
    M.predictor.register_forward_pre_hook(lambda m, x: D.__setitem__("cls", x[0].detach()[:, 0])); evaluate(0)
def before(step, pred, tgt):
    s = D["s"] = {k: float(v) for k, v in J.PARTS.items()}; f, e = fit(pred.detach()[:, 0], tgt[:, 0]); s.update({"b_" + k: v for k, v in f.items()}); D["e"] = (500 * e).tolist()
    s.update(n_student=float(D["cls"].float().norm(dim=-1).mean()), n_pred=float(pred.detach().float().norm(dim=-1).mean()), n_teacher=float(tgt.float().norm(dim=-1).mean()))
    J.GRAD_PARTS = step % 100 == 99                                     # graph kept only for the next step
    if step % 100 == 0 and J.GPARTS:                                    # gradient size of each weighted term on the student encoder
        ps = [p for p in M.encoder.parameters()]; gs = {k: torch.autograd.grad(v, ps, retain_graph=True, allow_unused=True) for k, v in J.GPARTS.items()}; s["term_grad"] = {k: norm([x for x in g if x is not None]) for k, g in gs.items()}; J.GPARTS.clear()
def grads(): g = lambda m: norm([p.grad for p in m.parameters() if p.grad is not None]); D["s"].update(g_enc=g(M.encoder), g_pred=g(M.predictor))
def after(step, loss, gn, lrs, idx, ids, att, msk):
    s = D["s"]; s.update(step=step, loss=loss, gn=gn, lr_pred=lrs[0], lr_enc=lrs[1], idx=idx, row=[round(x, 3) for x in D["e"]], nm=msk.sum(1).tolist(), nt=att.sum(1).tolist()); D["sf"].write(json.dumps(s) + "\n")
    if step % 100 == 0 or step in (10, 25, 50, 150, 250): evaluate(step); D["sf"].flush()
    if step in SNAP:
        from copy import deepcopy
        deepcopy(M.encoder).cpu().half().save_pretrained(D["out"] / f"snap{step}/encoder"); D["tok"].save_pretrained(D["out"] / f"snap{step}/encoder")
@torch.no_grad()
def evaluate(step):
    st = (M.encoder.training, M.predictor.training); M.encoder.eval(); M.predictor.eval(); hold = D["cls"]; Z = {k: [] for k in ("student", "pred", "teacher_masked", "teacher_clean")}
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for ids, att, msk in D["pb"]:
            ids, att, msk = ids.cuda(), att.cuda(), msk.cuda().bool(); c = M.encoder(input_ids=ids, attention_mask=att).last_hidden_state[:, :1]; w = ids.masked_fill(msk, D["tok"].mask_token_id)
            Z["student"].append(c[:, 0]); Z["pred"].append(M.predictor(c)[:, 0]); Z["teacher_masked"].append(M.target_encoder(input_ids=w, attention_mask=att).last_hidden_state[:, 0]); Z["teacher_clean"].append(M.target_encoder(input_ids=ids, attention_mask=att).last_hidden_state[:, 0])
    M.encoder.train(st[0]); M.predictor.train(st[1]); D["cls"] = hold; Z = {k: torch.cat(v).float() for k, v in Z.items()}; o = dict(step=step, **{k: spec(v) for k, v in Z.items()}); f, e = fit(Z["pred"], Z["teacher_masked"]); o["fit"] = f
    d = lambda a, b: float(1000 * (1 - F.cosine_similarity(a, b).mean())); o.update(lag=d(Z["student"], Z["teacher_clean"]), mask_effect=d(Z["teacher_clean"], Z["teacher_masked"]))
    t = F.normalize(Z["teacher_masked"], dim=-1); tot = ((t - t.mean(0)) ** 2).sum(); L = sorted(set(D["plang"])); ix = {l: torch.tensor([j for j, x in enumerate(D["plang"]) if x == l]).cuda() for l in L}
    o["lang_share"] = float(sum(len(ix[l]) * ((t[ix[l]].mean(0) - t.mean(0)) ** 2).sum() for l in L) / tot); o["lang_inv"] = {l: float(500 * e[ix[l]].mean()) for l in L}; o["lang_var"] = {l: float(500 * ((t[ix[l]] - t[ix[l]].mean(0)) ** 2).sum(-1).mean()) for l in L}
    th, tt, t0 = list(M.encoder.parameters()), list(M.target_encoder.parameters()), D["th0"]; n0 = norm(t0); o.update(ema_gap=norm([a - b for a, b in zip(th, tt)]) / n0, from_init=norm([a - b for a, b in zip(th, t0)]) / n0, teacher_from_init=norm([a - b for a, b in zip(tt, t0)]) / n0)
    D["pf"].write(json.dumps(o) + "\n"); D["pf"].flush()
