"""SHAP-based feature selection on the two final candidates (week 12). Target Fres_rms.

python exp_shap_final.py <derived.parquet> <feats_D.txt> one|four
  one  : per-axis I (Ridge, log target): Fx I+EMA, Fy I, Fz I+EMA → sqrt(Fx²+Fy²+Fz²)
  four : Fres gate between D+LGBM (Ridge D + LightGBM residual) and I+EMA, ext ramp 1.4→1.6 and 1.0→2.0
For every component: SHAP mean |value| on the model fitted to the fit files (no CV_last leakage),
keep top-k, refit, re-combine. k on CV_last; test reported for every k.  → results/shap_final_<mode>.csv
"""
import os, sys, time
import numpy as np
import pandas as pd
import shap
import lightgbm as lgb
import cnc_common as C

src, ffile, MODE = sys.argv[1:4]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
df = pd.read_parquet(src).sort_values(["cond", "file_idx", "t"]).reset_index(drop=True)
D = open(ffile, encoding="utf-8").read().split()
POOL = open(src + ".feats.txt", encoding="utf-8").read().split()
df["log_ae"], df["log_ap"] = np.log(df.ae), np.log(df.ap)
I = [c for c in D if "_r10*" not in c] + ["log_ae", "log_ap"]
TEMPF = [c for c in POOL if c.endswith(("_r50", "_sd10", "_d1", "_std/rms", "_p2p/rms", "_imbalance"))]
CTX = C.COND_FEATS + C.CTX_FEATS + ["log_ae", "log_ap"]
tr = (df.split == "train").to_numpy(); te = ~tr
fit = tr & ~df.is_last_train.to_numpy(); val = df.is_last_train.to_numpy()
no8 = (df.cond != "exp08").to_numpy()
ALL = np.ones(len(df), bool)
grp = df.group.to_numpy()
mx = df[tr].groupby("cond").cum_pass.max()
ext = (df.cum_pass / df.cond.map(mx)).to_numpy()
t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)


def ema(p, span=2):
    return pd.Series(p).groupby(grp).transform(lambda s: s.ewm(span=span, adjust=False).mean()).to_numpy()


class Lin:
    """Ridge on standardized features; alpha on CV_last; keeps the fit-only model for SHAP."""
    def __init__(self, feats, y, logt):
        self.f, self.y, self.logt = list(dict.fromkeys(feats)), y, logt
        self.alpha = min(np.logspace(-3, 4, 15), key=lambda a: C.metrics(y[val], self._fp(fit, val, a))["RMSE"])
        self.fit_all = self._fp(fit, ALL, self.alpha)          # fit-only model, all rows
        self.tr_all = self._fp(tr, ALL, self.alpha)            # all-train model, all rows
    def _fp(self, mf, mp, a, keep=False):
        X = df.loc[mf, self.f].to_numpy(np.float64); mu, sd = X.mean(0), X.std(0) + 1e-12
        Z = (X - mu) / sd; t = np.log(self.y[mf]) if self.logt else self.y[mf]; tm = t.mean()
        w = np.linalg.solve(Z.T @ Z + a * np.eye(len(self.f)), Z.T @ (t - tm))
        if mf is fit: self.w, self.mu, self.sd, self.tm = w, mu, sd, tm
        p = ((df.loc[mp, self.f].to_numpy(np.float64) - mu) / sd) @ w + tm
        return np.exp(p) if self.logt else p
    def rank(self):
        self._fp(fit, val, self.alpha)                          # sets fit-only weights
        Zs = (df.loc[fit, self.f].sample(20000, random_state=0).to_numpy(np.float64) - self.mu) / self.sd
        sv = np.abs(shap.LinearExplainer((self.w, self.tm), Zs).shap_values(Zs)).mean(0)
        return pd.Series(sv, index=self.f).sort_values(ascending=False)


def lgb_resid(feats, resid):
    params = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.5,
                  bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=os.cpu_count())
    f = list(dict.fromkeys(feats))
    m = lgb.train(params, lgb.Dataset(df.loc[fit, f].to_numpy(np.float32), resid[fit]), 2000,
                  valid_sets=[lgb.Dataset(df.loc[val, f].to_numpy(np.float32), resid[val])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    return m, f, m.predict(df[f].to_numpy(np.float32), num_iteration=m.best_iteration)


def lgb_rank(m, f):
    Xs = df.loc[fit, f].sample(5000, random_state=0).to_numpy(np.float32)
    sv = np.abs(shap.TreeExplainer(m).shap_values(Xs)).mean(0)
    return pd.Series(sv, index=f).sort_values(ascending=False)


def top(rank, k):
    keep = rank.index[:k].tolist()
    return keep + [c for c in CTX if c in rank.index and c not in keep]


def score(name, k, pv, pt, rows, extra=None):
    y = df.Fres_rms.to_numpy()
    a, b = C.metrics(y[te], pt), C.metrics(y[te & no8], pt[no8[te]])
    per = {c: C.metrics(y[te & (df.cond == c).to_numpy()], pt[(df.cond[te] == c).to_numpy()])["RMSE"] for c in sorted(df.cond.unique())}
    r = dict(model=name, k=k, CV_last=C.metrics(y[val], pv)["RMSE"], ALL=a["RMSE"], ALL_R2=a["R2"], no08=b["RMSE"], no08_R2=b["R2"], **per, **(extra or {}))
    rows.append(r)
    log(f"{name:24s} k={str(k):>5s} CV_last {r['CV_last']:6.2f} | ALL {r['ALL']:6.2f} (R2 {r['ALL_R2']:.3f}) | no08 {r['no08']:6.2f} (R2 {r['no08_R2']:.3f}) | "
        + " ".join(f"{c}:{v:.1f}" for c, v in per.items()))


rows = []
KS = [20, 50, 100, 150, 200]

if MODE == "one":
    AX = {"Fx_rms": True, "Fy_rms": False, "Fz_rms": True}           # True = apply EMA
    base, ranks = {}, {}
    for ax, sm in AX.items():
        m = Lin(I, df[ax].to_numpy(np.float64), True)
        base[ax] = (m, sm); ranks[ax] = m.rank()
        ranks[ax].to_csv(f"{OUT}/shap_rank_one_{ax}.csv", header=["mean_abs_shap"])
        log(ax, "alpha", m.alpha, "top10:", ", ".join(ranks[ax].index[:10]))

    def combine(models):
        pv = np.sqrt(sum((ema(m.fit_all) if sm else m.fit_all) ** 2 for m, sm in models)); pt = np.sqrt(sum((ema(m.tr_all) if sm else m.tr_all) ** 2 for m, sm in models))
        return pv[val], pt[te]
    score("축별 I (전체 변수)", len(I), *combine(base.values()), rows)
    for k in KS:
        ms = [(Lin(top(ranks[ax], k), df[ax].to_numpy(np.float64), True), sm) for ax, sm in AX.items()]
        score("축별 I (SHAP top-k)", k, *combine(ms), rows)

elif MODE == "four":
    y = df.Fres_rms.to_numpy(np.float64)
    mD = Lin(D, y, False); rD = mD.rank(); log("D alpha", mD.alpha, "top10:", ", ".join(rD.index[:10]))
    mI = Lin(I, y, True); rI = mI.rank(); log("I alpha", mI.alpha, "top10:", ", ".join(rI.index[:10]))
    LF = D + TEMPF
    g, gf, corr = lgb_resid(LF, y - mD.fit_all); rG = lgb_rank(g, gf); log("LGBM iters", g.best_iteration, "top10:", ", ".join(rG.index[:10]))
    for nm, r in (("D", rD), ("I", rI), ("LGBM", rG)):
        r.to_csv(f"{OUT}/shap_rank_four_{nm}.csv", header=["mean_abs_shap"])

    def gate(dv, dt, iv, it, a_, b_):
        w = np.clip((ext - a_) / (b_ - a_), 0, 1)
        return (1 - w[val]) * dv + w[val] * iv, (1 - w[te]) * dt + w[te] * it

    def run(label, k, mD_, corr_, mI_):
        dv, dt = mD_.fit_all[val] + corr_[val], mD_.tr_all[te] + corr_[te]
        iv, it = ema(mI_.fit_all)[val], ema(mI_.tr_all)[te]
        score(f"{label} D+LGBM", k, dv, dt, rows)
        score(f"{label} I+EMA", k, iv, it, rows)
        for a_, b_ in ((1.4, 1.6), (1.0, 2.0)):
            score(f"{label} gate {a_}-{b_}", k, *gate(dv, dt, iv, it, a_, b_), rows)
    run("전체 변수", "all", mD, corr, mI)
    for k in KS:
        mD_k = Lin(top(rD, k), y, False)
        lf_k = top(rG, k)
        _, _, corr_k = lgb_resid(lf_k, y - mD_k.fit_all)
        mI_k = Lin(top(rI, k), y, True)
        run("SHAP top-k", k, mD_k, corr_k, mI_k)

pd.DataFrame(rows).to_csv(f"{OUT}/shap_final_{MODE}.csv", index=False)
log("done")
