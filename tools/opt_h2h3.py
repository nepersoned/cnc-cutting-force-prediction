"""MAPE-oriented tuning of the two best models (H2: gate on all axes, H3: gate on Fz only).

python tools/opt_h2h3.py
Same data, features, sensors (SOUND1 removed, Z current as 3-phase magnitude) and preset gate as the notebook.
What changes is the training objective and the selection metric:
  - D Ridge: sample weights 1/y^2 (relative squared error) vs plain, alpha by CV_last MAPE
  - LightGBM residual: L2 (plain), L2 with 1/y^2 weights, L1 with 1/y weights (= MAPE form)
  - I log-Ridge alpha and EMA span by CV_last MAPE
Every choice uses only the CV_last file; test MAPE is reported at the end.  → results/opt_h2h3.csv
"""
import glob, os, re, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.cluster import KMeans
warnings.filterwarnings("ignore")
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)

# ---------------- data (same as notebook 1-2) -------------------------------------------------
frames = []
for f in sorted(glob.glob("cache/4000_exp*_win640_spec.parquet")):
    m = re.search(r"(exp\d+)_S\d+_F\d+_ae(\d+)u_ap(\d+)u", os.path.basename(f))
    d = pd.read_parquet(f).assign(cond=m.group(1), ae=int(m.group(2)) / 1000, ap=int(m.group(3)) / 1000)
    km = KMeans(2, n_init=10, random_state=0).fit(np.log1p(d[["Fres_std"]]))
    lab = (km.labels_ == np.argmax(km.cluster_centers_.ravel())).astype(float)
    d["cutting"] = (pd.Series(lab).groupby(d.file_no.to_numpy()).transform(lambda s: s.rolling(5, center=True, min_periods=1).mean()) > 0.5).to_numpy()
    n = d.groupby("file_no").size(); d["truncated"] = d.file_no.isin(n[n < 0.5 * n.median()].index)
    frames.append(d)
df = pd.concat(frames, ignore_index=True); df = df[df.cutting & ~df.truncated].copy()
df["file_idx"] = df.groupby("cond").cum_pass.rank(method="dense").astype(int)
n_tr = np.ceil(df.groupby("cond").file_idx.transform("max") * 0.7)
df["split"] = np.where(df.file_idx <= n_tr, "train", "test"); df["is_last_train"] = df.file_idx == n_tr
df["group"] = df.cond + "#" + df.file_idx.astype(str)
df = df.sort_values(["cond", "file_idx", "t"]).reset_index(drop=True)
for c in df.select_dtypes("float64").columns: df[c] = df[c].astype(np.float32)
log("data", df.shape)

tr = (df.split == "train").to_numpy(); te = ~tr
fit = tr & ~df.is_last_train.to_numpy(); val = df.is_last_train.to_numpy()
no8 = (df.cond != "exp08").to_numpy(); GRP = df.group.to_numpy(); CONDS = sorted(df.cond.unique())
SENS = [c for c in df.columns if c.endswith(("_mean", "_std", "_rms", "_p2p")) and not c.startswith(("Fx", "Fy", "Fz", "Fres", "Spindle_V"))]
CTX = ["ae", "ap", "cum_pass", "t"]

# ---------------- features (same as notebook 5-1, sensors = all but SOUND1) ----------------------
for st in ("rms", "std"):
    df[f"Z_Current_3p_{st}"] = np.sqrt(sum(df[f"Z_Current_{p}_{st}"].astype(np.float64) ** 2 for p in "RST")).astype(np.float32)
S = [c for c in SENS if not c.startswith(("Z_Current", "SOUND1"))] + ["Z_Current_3p_rms", "Z_Current_3p_std"]
for c in S:
    df[f"{c}*ae"], df[f"{c}*ap"] = (df[c] * df.ae).astype(np.float32), (df[c] * df.ap).astype(np.float32)
    g = df.groupby("group")[c]
    df[f"{c}_r10"] = g.transform(lambda s: s.rolling(10, min_periods=1).mean()).astype(np.float32)
    df[f"{c}_r10*ae"], df[f"{c}_r10*ap"] = (df[f"{c}_r10"] * df.ae).astype(np.float32), (df[f"{c}_r10"] * df.ap).astype(np.float32)
    if not c.startswith("Z_Current_3p"):
        df[f"{c}_r50"] = g.transform(lambda s: s.rolling(50, min_periods=1).mean()).astype(np.float32)
        df[f"{c}_sd10"] = g.transform(lambda s: s.rolling(10, min_periods=2).std()).fillna(0).astype(np.float32)
        df[f"{c}_d1"] = g.diff().fillna(0).astype(np.float32)
df["log_ae"], df["log_ap"] = np.log(df.ae), np.log(df.ap)
for ch in sorted({c.rsplit("_", 1)[0] for c in S if not c.startswith("Z_Current_3p")}):
    rms = df[f"{ch}_rms"] + 1e-9
    df[f"{ch}_std/rms"], df[f"{ch}_p2p/rms"] = (df[f"{ch}_std"] / rms).astype(np.float32), (df[f"{ch}_p2p"] / rms).astype(np.float32)
D_F = S + [f"{c}*{k}" for c in S for k in ("ae", "ap")] + [f"{c}_r10" for c in S] + [f"{c}_r10*{k}" for c in S for k in ("ae", "ap")] + CTX
I_F = S + [f"{c}*{k}" for c in S for k in ("ae", "ap")] + [f"{c}_r10" for c in S] + CTX + ["log_ae", "log_ap"]
L_F = list(dict.fromkeys(D_F + [c for c in df.columns if c.endswith(("_r50", "_sd10", "_d1", "_std/rms", "_p2p/rms"))]))
log(f"features D {len(D_F)}, I {len(I_F)}, LGBM {len(L_F)}")

mape = lambda y, p: float(np.mean(np.abs(p - y) / y) * 100)
rmse = lambda y, p: float(np.sqrt(np.mean((p - y) ** 2)))
ALPHAS = np.logspace(-3, 4, 8)


def ridge(feats, y, logt=False, weighted=False):
    """Ridge with optional 1/y^2 weights; alpha by CV_last MAPE. returns (fit-only preds, all-train preds) on all rows"""
    t = np.log(y) if logt else y; inv = np.exp if logt else (lambda v: v)
    X = df[feats].to_numpy(np.float64)
    def gram(m):
        w = (1 / y[m] ** 2) if weighted else np.ones(m.sum()); w = w / w.mean()
        Xm = X[m]; mu = (w[:, None] * Xm).sum(0) / w.sum(); sd = Xm.std(0) + 1e-12
        Z = (Xm - mu) / sd; tm = (w * t[m]).sum() / w.sum()
        return (Z * w[:, None]).T @ Z, (Z * w[:, None]).T @ (t[m] - tm), mu, sd, tm
    G, b, mu, sd, tm = gram(fit); Zv = (X[val] - mu) / sd
    W = {a: np.linalg.solve(G + a * np.eye(len(b)), b) for a in ALPHAS}
    a = min(W, key=lambda a: mape(y[val], inv(Zv @ W[a] + tm)))
    fit_all = inv(((X - mu) / sd) @ W[a] + tm)
    G2, b2, mu2, sd2, tm2 = gram(tr)
    tr_all = inv(((X - mu2) / sd2) @ np.linalg.solve(G2 + a * np.eye(len(b2)), b2) + tm2)
    return fit_all, tr_all, a


def lgb_res(base_fit, y, mode):
    r = y - base_fit
    if mode == "l2": obj, w = "regression", None
    elif mode == "l2w": obj, w = "regression", 1 / y ** 2
    else: obj, w = "regression_l1", 1 / y
    params = dict(objective=obj, learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.5,
                  bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0, num_threads=os.cpu_count())
    Xf, Xv = df.loc[fit, L_F].to_numpy(np.float32), df.loc[val, L_F].to_numpy(np.float32)
    dtr = lgb.Dataset(Xf, r[fit], weight=None if w is None else w[fit] / w[fit].mean())
    dvl = lgb.Dataset(Xv, r[val], weight=None if w is None else w[val] / w[fit].mean())
    m = lgb.train(params, dtr, 2000, valid_sets=[dvl], callbacks=[lgb.early_stopping(100, verbose=False)])
    return m.predict(df[L_F].to_numpy(np.float32), num_iteration=m.best_iteration), m.best_iteration


def ema(p, span):
    return p if span == 1 else pd.Series(p).groupby(GRP).transform(lambda s: s.ewm(span=span, adjust=False).mean()).to_numpy()


AX = ["Fx_rms", "Fy_rms", "Fz_rms"]
P = {}                                                      # P[ax][name] = (fit-only preds, all-train preds)
for ax in AX:
    y = df[ax].to_numpy(np.float64); P[ax] = {}
    # I: log-Ridge, alpha by CV_last MAPE (RMSE-alpha kept for reference), EMA span by CV_last MAPE
    fI, tI, aI = ridge(I_F, y, logt=True)
    span = min([1, 2, 5, 10], key=lambda s: mape(y[val], ema(fI, s)[val]))
    P[ax]["I"] = (ema(fI, span), ema(tI, span))
    for wD in (False, True):
        fD, tD, aD = ridge(D_F, y, weighted=wD)
        for mode in ("none", "l2", "l2w", "l1w"):                # none = 순수 Ridge (잔차 보정 없음)
            c, it = (np.zeros(len(df)), 0) if mode == "none" else lgb_res(fD, y, mode)
            P[ax][f"D{'w' if wD else ''}+{mode}"] = (fD + c, tD + c)
            log(f"{ax} D{'(1/y²)' if wD else ''} alpha {aD:g} + LGBM {mode} ({it} trees): CV_last MAPE {mape(y[val], (fD + c)[val]):.2f}%")
    log(f"{ax} I alpha {aI:g}, EMA span {span}: CV_last MAPE {mape(y[val], P[ax]['I'][0][val]):.2f}%")

ext = (df.cum_pass / df.cond.map(df[tr].groupby("cond").cum_pass.max())).to_numpy(); wg = np.clip(ext - 1.0, 0, 1)
Yr = df.Fres_rms.to_numpy(np.float64); yt = Yr[te]; k8 = no8[te]; cte = df.cond.to_numpy()[te]
rows = []


def combine(dkey, gate_axes, pick):
    parts = {}
    for ax in AX:
        Dk = pick[ax] if pick else dkey
        f_, t_ = P[ax][Dk]
        if ax in gate_axes:
            f_, t_ = (1 - wg) * f_ + wg * P[ax]["I"][0], (1 - wg) * t_ + wg * P[ax]["I"][1]
        parts[ax] = (f_, t_)
    pv = np.sqrt(sum(np.clip(a[0], 0, None) ** 2 for a in parts.values()))[val]
    pt = np.sqrt(sum(np.clip(a[1], 0, None) ** 2 for a in parts.values()))[te]
    return pv, pt


def score(name, pv, pt):
    r = dict(model=name, CV_last_MAPE=mape(Yr[val], pv), MAPE=mape(yt, pt), MAPE_no08=mape(yt[k8], pt[k8]),
             RMSE=rmse(yt, pt), RMSE_no08=rmse(yt[k8], pt[k8]), **{f"{c}": mape(yt[cte == c], pt[cte == c]) for c in CONDS})
    rows.append(r)
    log(f"{name:44s} CV_last {r['CV_last_MAPE']:5.2f}% | test MAPE {r['MAPE']:5.2f}% (정상 {r['MAPE_no08']:4.2f}%) | RMSE {r['RMSE']:6.2f} | "
        + " ".join(f"{c}:{r[c]:.2f}" for c in CONDS))


for hname, gate_axes in (("H2", AX), ("H3", ["Fz_rms"])):
    for dk in P["Fx_rms"]:
        if dk == "I": continue
        score(f"{hname} | D 설정 {dk}", *combine(dk, gate_axes, None))
    # per-axis best D setting by CV_last MAPE of that axis
    pick = {ax: min([k for k in P[ax] if k != "I"], key=lambda k: mape(df[ax].to_numpy()[val], P[ax][k][0][val])) for ax in AX}
    score(f"{hname} | 축별 CV_last 선택 {pick}", *combine(None, gate_axes, pick))

R = pd.DataFrame(rows); R.to_csv("results/opt_h2h3.csv", index=False)
for h in ("H2", "H3"):
    s = R[R.model.str.startswith(h)]; b = s.loc[s.CV_last_MAPE.idxmin()]
    print(f"\n{h}: CV_last MAPE 최저 설정 → {b.model}\n   test MAPE {b.MAPE:.2f}% (정상 {b.MAPE_no08:.2f}%), RMSE {b.RMSE:.2f}")
log("done")
