"""Mass derived features + SHAP-based selection for Ridge (target Fres_rms), week 12.

python exp_shap_select.py [--prepared path] [--target Fres_rms]
1. build ~1,300 derived features (ratios, 3-phase aggregates, rolling, diffs, condition/wear interactions)
2. for each feature pool: Ridge on all → SHAP (LinearExplainer) mean |value| on the fit files → top-k Ridge
3. alpha and k picked on CV_last (last training file per condition); test reported overall and without exp08
Results → results/shap_select.csv, results/shap_rank_<pool>.csv
"""
import os, sys, time
import numpy as np
import pandas as pd
import shap
import cnc_common as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
PREP, Y = arg("--prepared", ""), arg("--target", "Fres_rms")
df = (pd.read_parquet(PREP) if PREP else C.load(spec=True)).sort_values(["cond", "file_idx", "t"]).reset_index(drop=True)
t0 = time.time()

# ---------------------------------------------------------------- derived features
BASE, SPECF = C.sensor_feats(df), C.extra_feats(df)
F = {}
chans = sorted({c.rsplit("_", 1)[0] for c in BASE})
for ch in chans:                                                    # shape ratios per channel
    rms = df[f"{ch}_rms"] + 1e-9
    F[f"{ch}_std/rms"], F[f"{ch}_p2p/rms"], F[f"{ch}_mean/rms"] = df[f"{ch}_std"] / rms, df[f"{ch}_p2p"] / rms, df[f"{ch}_mean"] / rms
for grp in ("Spindle_C", "X_Current", "Y_Current", "Z_Current"):    # 3-phase aggregates
    ph = [f"{grp}_{p}" for p in "RST" if f"{grp}_{p}_rms" in df]
    if len(ph) < 2: continue
    for st in ("mean", "std", "rms", "p2p"):
        F[f"{grp}_3p_{st}"] = df[[f"{p}_{st}" for p in ph]].mean(1)
    r = df[[f"{p}_rms" for p in ph]]
    F[f"{grp}_imbalance"] = (r.max(1) - r.min(1)) / (r.mean(1) + 1e-9)
F["SpC/XC"] = F["Spindle_C_3p_rms"] / (F["X_Current_3p_rms"] + 1e-9)       # cross-sensor ratios
F["SpC/YC"] = F["Spindle_C_3p_rms"] / (F["Y_Current_3p_rms"] + 1e-9)
F["XC/YC"] = F["X_Current_3p_rms"] / (F["Y_Current_3p_rms"] + 1e-9)
F["ZC/XC"] = F["Z_Current_3p_rms"] / (F["X_Current_3p_rms"] + 1e-9)
F["ACC1/ACC2"] = df.ACC_1_rms / (df.ACC_2_rms + 1e-9)
F["ACC*SpC"] = df.ACC_1_rms * F["Spindle_C_3p_rms"]
F = pd.DataFrame(F, index=df.index).astype(np.float32)
CORE = BASE + SPECF + list(F.columns)
df = pd.concat([df, F], axis=1)

D = {}
g = df.groupby("group")
for c in BASE:                                                      # temporal
    s = g[c]
    D[f"{c}_r10"] = s.transform(lambda x: x.rolling(10, min_periods=1).mean())
    D[f"{c}_r50"] = s.transform(lambda x: x.rolling(50, min_periods=1).mean())
    D[f"{c}_sd10"] = s.transform(lambda x: x.rolling(10, min_periods=2).std()).fillna(0)
    D[f"{c}_d1"] = s.diff().fillna(0)
D = pd.DataFrame(D, index=df.index).astype(np.float32)
TEMP = list(D.columns)
df = pd.concat([df, D], axis=1)

I = {}
for c in CORE + [f"{c}_r10" for c in BASE]:                         # condition interactions
    I[f"{c}*ae"], I[f"{c}*ap"], I[f"{c}*aeap"] = df[c] * df.ae, df[c] * df.ap, df[c] * df.ae * df.ap
for c in BASE:                                                      # wear interaction
    I[f"{c}*pass"] = df[c] * df.cum_pass
I = pd.DataFrame(I, index=df.index).astype(np.float32)
INTER = list(I.columns)
df = pd.concat([df, I], axis=1)
CTX = C.COND_FEATS + C.CTX_FEATS
print(f"features built in {time.time()-t0:.0f}s: core {len(CORE)}, temporal {len(TEMP)}, interaction {len(INTER)}", flush=True)

POOLS = {
    "B 상호작용 (현재 최고)": BASE + [f"{c}*{k}" for c in BASE for k in ("ae", "ap")] + CTX,
    "전체 파생변수": CORE + TEMP + INTER + CTX,
}

tr_m = (df.split == "train").to_numpy(); te_m = ~tr_m
fit_m = tr_m & ~df.is_last_train.to_numpy(); val_m = df.is_last_train.to_numpy()
no8 = (df.cond != "exp08").to_numpy()
ALPHAS = np.logspace(-3, 5, 17)
y_all = df[Y].to_numpy(np.float64)


class FastRidge:
    """Ridge for many alphas from one Gram matrix (standardized X, centered y)."""
    def __init__(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        Z = (X - self.mu) / self.sd
        self.ym = y.mean()
        self.G, self.b = Z.T @ Z, Z.T @ (y - self.ym)
        self.n = len(y)
    def coef(self, a):
        return np.linalg.solve(self.G + a * np.eye(len(self.b)), self.b)      # same alpha scale as sklearn Ridge
    def predict(self, X, w):
        return ((X - self.mu) / self.sd) @ w + self.ym


def ridge_cv(feats):
    """alpha on CV_last, then refit on all training files. returns dict"""
    Xf = df.loc[fit_m, feats].to_numpy(np.float64); Xv = df.loc[val_m, feats].to_numpy(np.float64)
    m = FastRidge(Xf, y_all[fit_m])
    sc = {a: C.metrics(y_all[val_m], m.predict(Xv, m.coef(a)))["RMSE"] for a in ALPHAS}
    a = min(sc, key=sc.get)
    w_fit = m.coef(a)
    Xt = df.loc[tr_m, feats].to_numpy(np.float64); Xe = df.loc[te_m, feats].to_numpy(np.float64)
    M = FastRidge(Xt, y_all[tr_m]); p = M.predict(Xe, M.coef(a))
    yt = y_all[te_m]; k8 = no8[te_m]
    return dict(alpha=a, CV_last=sc[a], fit_model=(m, w_fit), pred=p,
                ALL=C.metrics(yt, p), no08=C.metrics(yt[k8], p[k8]))


rows = []
for pool, feats in POOLS.items():
    feats = list(dict.fromkeys(feats))
    t1 = time.time(); r = ridge_cv(feats)
    print(f"[{pool}] all {len(feats)} feats: CV_last {r['CV_last']:.2f} | ALL {r['ALL']['RMSE']:.2f} (R2 {r['ALL']['R2']:.3f}) | no08 {r['no08']['RMSE']:.2f} (R2 {r['no08']['R2']:.3f})  {time.time()-t1:.0f}s", flush=True)
    rows.append(dict(pool=pool, k=len(feats), alpha=r["alpha"], CV_last=r["CV_last"], ALL_RMSE=r["ALL"]["RMSE"], ALL_R2=r["ALL"]["R2"],
                     no08_RMSE=r["no08"]["RMSE"], no08_R2=r["no08"]["R2"], no08_bias=r["no08"]["bias"]))
    # SHAP on the model fitted to the fit files only (no leakage into the CV_last choice of k)
    m, w = r["fit_model"]
    Zs = (df.loc[fit_m, feats].sample(20000, random_state=0).to_numpy(np.float64) - m.mu) / m.sd
    expl = shap.LinearExplainer((w, m.ym), Zs)
    sv = np.abs(expl.shap_values(Zs)).mean(0)
    rank = pd.DataFrame({"feature": feats, "mean_abs_shap": sv}).sort_values("mean_abs_shap", ascending=False)
    rank.to_csv(f"{OUT}/shap_rank_{pool.split()[0]}.csv", index=False)
    print("  top 15:", ", ".join(rank.feature.head(15)), flush=True)
    for k in [10, 20, 30, 50, 75, 100, 150, 200, 300, 400]:
        if k >= len(feats): break
        sub = rank.feature.head(k).tolist()
        sub += [c for c in CTX if c not in sub]                      # always keep condition / wear context
        r2 = ridge_cv(sub)
        print(f"  top{k:4d}: CV_last {r2['CV_last']:.2f} | ALL {r2['ALL']['RMSE']:.2f} (R2 {r2['ALL']['R2']:.3f}) | no08 {r2['no08']['RMSE']:.2f} (R2 {r2['no08']['R2']:.3f})", flush=True)
        rows.append(dict(pool=pool, k=k, alpha=r2["alpha"], CV_last=r2["CV_last"], ALL_RMSE=r2["ALL"]["RMSE"], ALL_R2=r2["ALL"]["R2"],
                         no08_RMSE=r2["no08"]["RMSE"], no08_R2=r2["no08"]["R2"], no08_bias=r2["no08"]["bias"]))
    pd.DataFrame(rows).to_csv(f"{OUT}/shap_select.csv", index=False)

r = pd.DataFrame(rows)
best = r.loc[r.groupby("pool").CV_last.idxmin()]
print("\nCV_last로 고른 k:"); print(best.round(3).to_string(index=False))
