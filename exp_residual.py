"""Fast residual models on top of Ridge D + ensemble candidates (week 12). Target Fres_rms.

python exp_residual.py <derived.parquet> <feats_D.txt>
Models (alpha / hyper-parameters on CV_last = last training file of each condition):
  D            Ridge on D features (interaction + 1 s rolling + rolling x condition)
  I            Ridge, log target, D-like features + log(ae), log(ap)
  D+LGBM       LightGBM on the D residual (extra temporal features from the derived pool)
  D+EMA        exponential smoothing of D predictions inside each file (past windows only)
Every model's CV_last and test predictions → results/ens_<name>.parquet (for exp_ensemble2.py)
"""
import os, sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb
import cnc_common as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
src, ffile = sys.argv[1:3]
df = pd.read_parquet(src).sort_values(["cond", "file_idx", "t"]).reset_index(drop=True)
D = open(ffile, encoding="utf-8").read().split()
POOL = open(src + ".feats.txt", encoding="utf-8").read().split()
BASE = C.sensor_feats(df)
df["log_ae"], df["log_ap"] = np.log(df.ae), np.log(df.ap)
I = [c for c in D if "_r10*" not in c] + ["log_ae", "log_ap"]          # = round-2 variant I (C + log condition)
Y = sys.argv[sys.argv.index("--target") + 1] if "--target" in sys.argv else "Fres_rms"; y = df[Y].to_numpy(np.float64)
SUF = "" if Y == "Fres_rms" else f"@{Y}"          # file suffix for per-axis runs
LEAN = "--lean" in sys.argv                       # only D, D+LGBM, I, I+EMA
tr = (df.split == "train").to_numpy(); te = ~tr
fit = tr & ~df.is_last_train.to_numpy(); val = df.is_last_train.to_numpy()
no8 = (df.cond != "exp08").to_numpy()
KEY = ["cond", "file_idx", "t"]


def ridge_fit_predict(feats, mf, mp_list, a, log=False):
    X = df.loc[mf, feats].to_numpy(np.float64); mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd; t = np.log(y[mf]) if log else y[mf]; tm = t.mean()
    w = np.linalg.solve(Z.T @ Z + a * np.eye(len(feats)), Z.T @ (t - tm))
    outs = []
    for mp in mp_list:
        p = ((df.loc[mp, feats].to_numpy(np.float64) - mu) / sd) @ w + tm
        outs.append(np.exp(p) if log else p)
    return outs


def ridge(feats, log=False):
    sc = {a: C.metrics(y[val], ridge_fit_predict(feats, fit, [val], a, log)[0])["RMSE"] for a in np.logspace(-3, 4, 15)}
    a = min(sc, key=sc.get)
    pv, pfit_all = ridge_fit_predict(feats, fit, [val, np.ones(len(df), bool)], a, log)   # fit-only model (for residual / val)
    pt, ptr_all = ridge_fit_predict(feats, tr, [te, np.ones(len(df), bool)], a, log)      # all-train model (for test)
    return dict(alpha=a, val=pv, test=pt, fit_all=pfit_all, tr_all=ptr_all)


def report(name, pv, pt, extra=""):
    a, b = C.metrics(y[te], pt), C.metrics(y[te & no8], pt[no8[te]])
    per = " ".join(f"{c}:{C.metrics(y[te & (df.cond == c).to_numpy()], pt[(df.cond[te] == c).to_numpy()])['RMSE']:.1f}" for c in sorted(df.cond.unique()))
    print(f">>> {name+SUF:16s} CV_last {C.metrics(y[val], pv)['RMSE']:6.2f} | ALL {a['RMSE']:6.2f} (R2 {a['R2']:.3f}) | no08 {b['RMSE']:6.2f} (R2 {b['R2']:.3f}) | {per} {extra}", flush=True)
    pd.concat([df.loc[val, KEY].assign(part="val", pred=pv), df.loc[te, KEY].assign(part="test", pred=pt)]).to_parquet(f"{OUT}/ens_{name.replace('+', '_')}{SUF}.parquet")


ONLY_I = "--only-I" in sys.argv
B = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else "D"   # label of the base Ridge
NO_I = "--no-I" in sys.argv                                # run only the I + residual part
TEMPF = [c for c in POOL if c.endswith(("_r50", "_sd10", "_d1"))] + [c for c in POOL if c.endswith(("_std/rms", "_p2p/rms", "_imbalance"))]
params = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.5,
              bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=os.cpu_count())
grp = df.group.to_numpy()
def ema(p, span):
    return pd.Series(p).groupby(grp).transform(lambda s: s.ewm(span=span, adjust=False).mean()).to_numpy()

t0 = time.time()
RI = None if NO_I else ridge(I, log=True)
if RI: report("I", RI["val"], RI["test"], f"alpha={RI['alpha']:.3g}")
if not ONLY_I:
    RD = ridge(D); report(B, RD["val"], RD["test"], f"alpha={RD['alpha']:.3g}")
print(f"ridge done {time.time()-t0:.0f}s", flush=True)

if not ONLY_I:
    # --- D + EMA smoothing of the prediction (causal, inside each file) ------------------
    best = min([2, 5, 10, 20, 50], key=lambda s: C.metrics(y[val], ema(RD["fit_all"], s)[val])["RMSE"])
    if not LEAN: report(f"{B}+EMA", ema(RD["fit_all"], best)[val], ema(RD["tr_all"], best)[te], f"span={best}")

    # --- D + LightGBM residual -----------------------------------------------------------
    LF = list(dict.fromkeys(D + TEMPF))
    res_fit = y - RD["fit_all"]                                  # residual of the fit-only Ridge
    dtr = lgb.Dataset(df.loc[fit, LF].to_numpy(np.float32), res_fit[fit])
    dvl = lgb.Dataset(df.loc[val, LF].to_numpy(np.float32), res_fit[val])
    m = lgb.train(params, dtr, 2000, valid_sets=[dvl], callbacks=[lgb.early_stopping(100, verbose=False)])
    corr_val = m.predict(df.loc[val, LF].to_numpy(np.float32), num_iteration=m.best_iteration)
    corr_te = m.predict(df.loc[te, LF].to_numpy(np.float32), num_iteration=m.best_iteration)
    report(f"{B}+LGBM", RD["val"] + corr_val, RD["test"] + corr_te, f"iters={m.best_iteration}, feats={len(LF)}")
    for s in (() if LEAN else (0.5,)):                                             # shrunk correction (less trust in the trees)
        report(f"{B}+LGBMx{s}", RD["val"] + s * corr_val, RD["test"] + s * corr_te)
print(f"D residuals done {time.time()-t0:.0f}s", flush=True)

# --- I + residuals (log space: final = I * exp(correction)) ---------------------------
if not NO_I:
    best = min([2, 5, 10, 20, 50], key=lambda s: C.metrics(y[val], ema(RI["fit_all"], s)[val])["RMSE"])
    report("I+EMA", ema(RI["fit_all"], best)[val], ema(RI["tr_all"], best)[te], f"span={best}")
    if not LEAN:
        LFI = list(dict.fromkeys(I + TEMPF))
        lres = np.log(y) - np.log(RI["fit_all"])
        dtr = lgb.Dataset(df.loc[fit, LFI].to_numpy(np.float32), lres[fit])
        dvl = lgb.Dataset(df.loc[val, LFI].to_numpy(np.float32), lres[val])
        m = lgb.train(params, dtr, 2000, valid_sets=[dvl], callbacks=[lgb.early_stopping(100, verbose=False)])
        cv_, ct_ = (m.predict(df.loc[mk, LFI].to_numpy(np.float32), num_iteration=m.best_iteration) for mk in (val, te))
        report("I+LGBM", RI["val"] * np.exp(cv_), RI["test"] * np.exp(ct_), f"iters={m.best_iteration}")
        report("I+LGBMx0.5", RI["val"] * np.exp(0.5 * cv_), RI["test"] * np.exp(0.5 * ct_))


print(f"all done {time.time()-t0:.0f}s", flush=True)
