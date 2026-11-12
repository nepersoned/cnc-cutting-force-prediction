"""Candidate #1 deep dive (week 12): per-axis Ridge with log target (I features), combined into Fres.

python exp_one.py <derived.parquet> <feats_D.txt>
1. alpha sensitivity (CV_last alpha vs fixed 1, 10, 100, 1000)
2. grouped SHAP: per sensor channel, SHAP values of all its derived columns are summed per sample
   (removes cancellation between near-duplicate columns), importance = mean |group sum|
3. backward elimination of sensor groups (weakest first, ranking summed over the 3 axes), refit, score
Results → results/one_alpha.csv, results/one_groups.csv, results/one_elim.csv
"""
import os, re, sys, time
import numpy as np
import pandas as pd
import cnc_common as C

src, ffile = sys.argv[1:3]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
df = pd.read_parquet(src).sort_values(["cond", "file_idx", "t"]).reset_index(drop=True)
D = open(ffile, encoding="utf-8").read().split()
df["log_ae"], df["log_ap"] = np.log(df.ae), np.log(df.ap)
I = [c for c in D if "_r10*" not in c] + ["log_ae", "log_ap"]
CTX = ["ae", "ap", "log_ae", "log_ap", "cum_pass", "t"]
AX = {"Fx_rms": True, "Fy_rms": False, "Fz_rms": True}            # True = EMA(span 2) on the prediction
tr = (df.split == "train").to_numpy(); te = ~tr
fit = tr & ~df.is_last_train.to_numpy(); val = df.is_last_train.to_numpy()
no8 = (df.cond != "exp08").to_numpy()
grp = df.group.to_numpy()
Yres = df.Fres_rms.to_numpy()
ALPHAS = np.logspace(-3, 4, 8)
t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)


def chan(c):
    """sensor channel of a derived column, or 'ctx'"""
    if c in CTX: return "ctx"
    m = re.match(r"(Spindle_C_[RST]|[XYZ]_Current_[RST]|ACC_[12]|SOUND1)", c)
    return m.group(1) if m else "other"


def ema(p):
    return pd.Series(p).groupby(grp).transform(lambda s: s.ewm(span=2, adjust=False).mean()).to_numpy()


class Lin:
    def __init__(self, feats, y, alpha=None):
        self.f, self.y = list(dict.fromkeys(feats)), np.log(y)
        Xf = df.loc[fit, self.f].to_numpy(np.float64); self.mu, self.sd = Xf.mean(0), Xf.std(0) + 1e-12
        Zf = (Xf - self.mu) / self.sd; self.tm = self.y[fit].mean()
        self.G, self.b = Zf.T @ Zf, Zf.T @ (self.y[fit] - self.tm)
        Zv = (df.loc[val, self.f].to_numpy(np.float64) - self.mu) / self.sd
        sc = {a: C.metrics(y[val], np.exp(Zv @ self._w(a) + self.tm))["RMSE"] for a in ALPHAS}
        self.alpha = alpha if alpha is not None else min(sc, key=sc.get)
        self.w = self._w(self.alpha)
        self.fit_all = np.exp(((df[self.f].to_numpy(np.float64) - self.mu) / self.sd) @ self.w + self.tm)
        Xt = df.loc[tr, self.f].to_numpy(np.float64); mu2, sd2 = Xt.mean(0), Xt.std(0) + 1e-12
        Zt = (Xt - mu2) / sd2; tm2 = self.y[tr].mean()
        w2 = np.linalg.solve(Zt.T @ Zt + self.alpha * np.eye(len(self.f)), Zt.T @ (self.y[tr] - tm2))
        self.tr_all = np.exp(((df[self.f].to_numpy(np.float64) - mu2) / sd2) @ w2 + tm2)
    def _w(self, a):
        return np.linalg.solve(self.G + a * np.eye(len(self.b)), self.b)
    def group_shap(self, n=20000):
        """exact linear SHAP (log space) summed per channel, mean |.| over a fit-file sample"""
        Z = (df.loc[fit, self.f].sample(n, random_state=0).to_numpy(np.float64) - self.mu) / self.sd
        S = (Z - Z.mean(0)) * self.w                          # SHAP of a linear model with independent masker
        ch = pd.Series([chan(c) for c in self.f])
        return pd.Series({g: np.abs(S[:, (ch == g).to_numpy()].sum(1)).mean() for g in ch.unique()})


def combine(models):
    pv = np.sqrt(sum((ema(m.fit_all) if sm else m.fit_all) ** 2 for m, sm in models))
    pt = np.sqrt(sum((ema(m.tr_all) if sm else m.tr_all) ** 2 for m, sm in models))
    return pv[val], pt[te]


def score(name, pv, pt, **extra):
    a, b = C.metrics(Yres[te], pt), C.metrics(Yres[te & no8], pt[no8[te]])
    per = {c: C.metrics(Yres[te & (df.cond == c).to_numpy()], pt[(df.cond[te] == c).to_numpy()])["RMSE"] for c in sorted(df.cond.unique())}
    r = dict(name=name, CV_last=C.metrics(Yres[val], pv)["RMSE"], ALL=a["RMSE"], ALL_R2=a["R2"], no08=b["RMSE"], no08_R2=b["R2"], **per, **extra)
    log(f"{name:34s} CV_last {r['CV_last']:6.2f} | ALL {r['ALL']:6.2f} (R2 {r['ALL_R2']:.3f}) | no08 {r['no08']:6.2f} (R2 {r['no08_R2']:.3f}) | "
        + " ".join(f"{c}:{v:.1f}" for c, v in per.items()) + (f" | {extra}" if extra else ""))
    return r


# 1. alpha sensitivity -------------------------------------------------------------------
rows = []
base = {ax: Lin(I, df[ax].to_numpy(np.float64)) for ax in AX}
log("CV_last alphas:", {ax: m.alpha for ax, m in base.items()})
rows.append(score("alpha = CV_last (축별)", *combine([(m, AX[ax]) for ax, m in base.items()])))
for a in (1.0, 10.0, 100.0, 1000.0, 10000.0):
    ms = [(Lin(I, df[ax].to_numpy(np.float64), alpha=a), sm) for ax, sm in AX.items()]
    rows.append(score(f"alpha = {a:g} (고정)", *combine(ms), alpha=a))
pd.DataFrame(rows).to_csv(f"{OUT}/one_alpha.csv", index=False)

# 2. grouped SHAP -----------------------------------------------------------------------
G = pd.DataFrame({ax: m.group_shap() for ax, m in base.items()})
G["sum_norm"] = (G / G.sum()).sum(1)                         # each axis normalized, then summed
G = G.sort_values("sum_norm", ascending=False)
G.to_csv(f"{OUT}/one_groups.csv")
print(G.round(4).to_string(), flush=True)

# 3. backward elimination by sensor group ---------------------------------------------------
order = [g for g in G.index[::-1] if g not in ("ctx", "other")]   # weakest first
rows, kept = [], [g for g in G.index if g not in ("ctx", "other")]
rows.append(score(f"센서 {len(kept)}개 (전체)", *combine([(m, AX[ax]) for ax, m in base.items()]), n_groups=len(kept), dropped=""))
for g in order[:-1]:
    kept.remove(g)
    feats = [c for c in I if chan(c) in kept or chan(c) in ("ctx", "other")]
    ms = [(Lin(feats, df[ax].to_numpy(np.float64)), sm) for ax, sm in AX.items()]
    rows.append(score(f"센서 {len(kept)}개 (-{g})", *combine(ms), n_groups=len(kept), n_feat=len(feats), dropped=g))
    pd.DataFrame(rows).to_csv(f"{OUT}/one_elim.csv", index=False)
log("done")
