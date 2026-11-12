"""Hybrid (week 12): candidate #1 (per-axis I, log-target Ridge) + D-family (per-axis D Ridge + LightGBM residual),
both on the same 14 sensors (sound removed). Combination rules are fixed in advance (no tuning on test).

python exp_hybrid.py <derived.parquet> <feats_D.txt>
Rules per axis a ∈ {Fx, Fy, Fz}, combined as sqrt(Fx²+Fy²+Fz²):
  H0 #1 only (I)                 H1 D-family only
  H2 ext gate 1.0→2.0, all axes  H3 Fx·Fy D-family, Fz ext gate 1.0→2.0
  H4 Fx·Fy D-family, Fz I        H5 average of I and D per axis
  H6 per-axis NNLS weights fitted on CV_last
Predictions saved → results/hyb_preds.parquet, scores → results/hybrid.csv
"""
import os, re, sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import nnls
import cnc_common as C

src, ffile = sys.argv[1:3]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
df = pd.read_parquet(src).sort_values(["cond", "file_idx", "t"]).reset_index(drop=True)
POOL = open(src + ".feats.txt", encoding="utf-8").read().split()
nosound = lambda fs: [c for c in fs if not c.startswith("SOUND1")]
D = nosound(open(ffile, encoding="utf-8").read().split())
df["log_ae"], df["log_ap"] = np.log(df.ae), np.log(df.ap)
I = [c for c in D if "_r10*" not in c] + ["log_ae", "log_ap"]
TEMPF = nosound([c for c in POOL if c.endswith(("_r50", "_sd10", "_d1", "_std/rms", "_p2p/rms", "_imbalance"))])
LF = list(dict.fromkeys(D + TEMPF))
AX = {"Fx_rms": True, "Fy_rms": False, "Fz_rms": True}            # EMA on the I prediction (as in #1)
tr = (df.split == "train").to_numpy(); te = ~tr
fit = tr & ~df.is_last_train.to_numpy(); val = df.is_last_train.to_numpy()
no8 = (df.cond != "exp08").to_numpy()
grp = df.group.to_numpy()
mx = df[tr].groupby("cond").cum_pass.max()
ext = (df.cum_pass / df.cond.map(mx)).to_numpy()
ALPHAS = np.logspace(-3, 4, 8)
t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
log(f"I {len(I)} feats, D {len(D)}, LGBM {len(LF)}")


def ema(p):
    return pd.Series(p).groupby(grp).transform(lambda s: s.ewm(span=2, adjust=False).mean()).to_numpy()


def ridge(feats, y, logt):
    """alpha on CV_last; returns (fit-only model preds on all rows, all-train model preds on all rows)"""
    def fp(mf, a):
        X = df.loc[mf, feats].to_numpy(np.float64); mu, sd = X.mean(0), X.std(0) + 1e-12
        Z = (X - mu) / sd; t = np.log(y[mf]) if logt else y[mf]; tm = t.mean()
        w = np.linalg.solve(Z.T @ Z + a * np.eye(len(feats)), Z.T @ (t - tm))
        p = ((df[feats].to_numpy(np.float64) - mu) / sd) @ w + tm
        return np.exp(p) if logt else p
    Xf = df.loc[fit, feats].to_numpy(np.float64); mu, sd = Xf.mean(0), Xf.std(0) + 1e-12
    Zf = (Xf - mu) / sd; t = np.log(y[fit]) if logt else y[fit]; tm = t.mean()
    G, b = Zf.T @ Zf, Zf.T @ (t - tm)
    Zv = (df.loc[val, feats].to_numpy(np.float64) - mu) / sd
    inv = (lambda p: np.exp(p)) if logt else (lambda p: p)
    a = min(ALPHAS, key=lambda a: C.metrics(y[val], inv(Zv @ np.linalg.solve(G + a * np.eye(len(b)), b) + tm))["RMSE"])
    return fp(fit, a), fp(tr, a), a


P = {}
for ax, sm in AX.items():
    y = df[ax].to_numpy(np.float64)
    fI, tI, aI = ridge(I, y, True)
    if sm: fI, tI = ema(fI), ema(tI)
    fD, tD, aD = ridge(D, y, False)
    params = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.5,
                  bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=os.cpu_count())
    r = y - fD
    m = lgb.train(params, lgb.Dataset(df.loc[fit, LF].to_numpy(np.float32), r[fit]), 2000,
                  valid_sets=[lgb.Dataset(df.loc[val, LF].to_numpy(np.float32), r[val])], callbacks=[lgb.early_stopping(100, verbose=False)])
    corr = m.predict(df[LF].to_numpy(np.float32), num_iteration=m.best_iteration)
    P[ax] = dict(I_val=fI[val], I_te=tI[te], D_val=(fD + corr)[val], D_te=(tD + corr)[te])
    for k in ("I", "D"):
        yt = y[te]; p = P[ax][f"{k}_te"]
        log(f"{ax} {k}: alpha {aI if k == 'I' else aD:g} | test ALL {C.metrics(yt, p)['RMSE']:.2f} | no08 {C.metrics(yt[no8[te]], p[no8[te]])['RMSE']:.2f} | exp08 {C.metrics(yt[~no8[te]], p[~no8[te]])['RMSE']:.2f}"
            + (f" | LGBM iters {m.best_iteration}" if k == "D" else ""))

pd.DataFrame({f"{k}@{ax}": v for ax in AX for k, v in P[ax].items() if k.endswith("_te")}).assign(
    cond=df.cond[te].values, file_idx=df.file_idx[te].values, t=df.t[te].values).to_parquet(f"{OUT}/hyb_preds.parquet")

Yv, Yt = df.Fres_rms.to_numpy()[val], df.Fres_rms.to_numpy()[te]
ev, et = ext[val], ext[te]
k8 = no8[te]
rows = []


def score(name, per_axis):
    """per_axis: {ax: (val_pred, test_pred)}"""
    pv = np.sqrt(sum(np.clip(v, 0, None) ** 2 for v, _ in per_axis.values()))
    pt = np.sqrt(sum(np.clip(t, 0, None) ** 2 for _, t in per_axis.values()))
    a, b = C.metrics(Yt, pt), C.metrics(Yt[k8], pt[k8])
    per = {c: C.metrics(Yt[(df.cond[te] == c).to_numpy()], pt[(df.cond[te] == c).to_numpy()])["RMSE"] for c in sorted(df.cond.unique())}
    r = dict(rule=name, CV_last=C.metrics(Yv, pv)["RMSE"], ALL=a["RMSE"], ALL_R2=a["R2"], no08=b["RMSE"], no08_R2=b["R2"], **per)
    rows.append(r)
    log(f"{name:34s} CV_last {r['CV_last']:6.2f} | ALL {r['ALL']:6.2f} (R2 {r['ALL_R2']:.3f}) | no08 {r['no08']:6.2f} (R2 {r['no08_R2']:.3f}) | "
        + " ".join(f"{c}:{v:.1f}" for c, v in per.items()))


g = lambda e: np.clip((e - 1.0) / 1.0, 0, 1)                    # preset ramp 1.0 → 2.0
mix = lambda ax, wv, wt: ((1 - wv) * P[ax]["D_val"] + wv * P[ax]["I_val"], (1 - wt) * P[ax]["D_te"] + wt * P[ax]["I_te"])
score("H0 1번만 (I)", {ax: (P[ax]["I_val"], P[ax]["I_te"]) for ax in AX})
score("H1 D 계열만", {ax: (P[ax]["D_val"], P[ax]["D_te"]) for ax in AX})
score("H2 외삽 게이트 1→2, 전 축", {ax: mix(ax, g(ev), g(et)) for ax in AX})
score("H3 Fx·Fy D, Fz 외삽 게이트 1→2", {ax: (mix(ax, g(ev), g(et)) if ax == "Fz_rms" else (P[ax]["D_val"], P[ax]["D_te"])) for ax in AX})
score("H4 Fx·Fy D, Fz I", {ax: ((P[ax]["I_val"], P[ax]["I_te"]) if ax == "Fz_rms" else (P[ax]["D_val"], P[ax]["D_te"])) for ax in AX})
score("H5 축마다 I·D 평균", {ax: mix(ax, 0.5, 0.5) for ax in AX})
W = {}
for ax in AX:
    w, _ = nnls(np.c_[P[ax]["D_val"], P[ax]["I_val"]], df[ax].to_numpy()[val]); W[ax] = w / w.sum()
score("H6 축마다 CV_last 가중 " + str({a[:2]: round(W[a][1], 2) for a in AX}), {ax: mix(ax, W[ax][1], W[ax][1]) for ax in AX})
pd.DataFrame(rows).to_csv(f"{OUT}/hybrid.csv", index=False)
log("done")
