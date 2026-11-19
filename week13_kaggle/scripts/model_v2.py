"""Kaggle v2 experiments on the 0.1 s window features (fast: seconds per fit).

python model_v2.py validate  → two-way condition-extrapolation validation (ae7→ae5 and ae5→ae7), per-sample MAPE
python model_v2.py final CONFIG → train on all, predict test, write submission_v2.csv with ID header
Ideas: regime split (cutting / idle, classified from sensors only), wider alpha, global scale.
"""
import sys, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.argv = [sys.argv[0], "lib"] + sys.argv[1:]
exec(open("C:/Users/kevin/cnc_work/model_v1.py", encoding="utf-8").read().split('df = load_train()')[0])   # reuse helpers
MODE = sys.argv[2]
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
df = load_train(); df, S = add_feats(df)
LOGS = [f"log_{c}" for c in S if c.endswith(("_rms", "_std", "_p2p"))]
FEATS = LOGS + S + ["log_ae", "log_ap", "log_layer"]
SPIN = [c for c in df.columns if c.startswith(("log_Spindle_C", "log_X_Current", "log_Y_Current"))]
# cutting label for training the regime classifier: per condition, wmed above the valley of its log histogram
df["cut"] = 0
for c, g in df.groupby("cond"):
    lw = np.log(g.wmed); thr = np.exp((np.percentile(lw, 15) + np.percentile(lw, 85)) / 2)
    df.loc[g.index, "cut"] = (g.wmed > thr).astype(int)
log("cut ratio by cond", df.groupby("cond").cut.mean().round(3).to_dict())


def fit_predict(tr, te, alpha, split):
    Xtr, Xte = tr[FEATS].to_numpy(np.float64), te[FEATS].to_numpy(np.float64)
    t = np.log(tr.wmed.to_numpy())
    if not split:
        return np.exp(ridge_fit(Xtr, t, alpha)(Xte))
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500)).fit(tr[SPIN], tr.cut)
    p = clf.predict_proba(te[SPIN])[:, 1]
    m1 = tr.cut.to_numpy() == 1
    fc = ridge_fit(Xtr[m1], t[m1], alpha); fi = ridge_fit(Xtr[~m1], t[~m1], alpha)
    lc, li = fc(Xte), fi(Xte)
    return np.exp(p * lc + (1 - p) * li), p


if MODE == "validate":
    rows = []
    for d_tr, d_va in ((7, 5), (5, 7)):
        tr, va = df[df.ae == d_tr].reset_index(drop=True), df[df.ae == d_va].reset_index(drop=True)
        orc = sample_mape(va, va.wmed.to_numpy())
        for split in (False, True):
            for alpha in (1e3, 1e4, 1e5, 1e6):
                out = fit_predict(tr, va, alpha, split)
                p = out[0] if split else out
                if split:
                    acc = ((out[1] > 0.5) == va.cut).mean()
                for sc in (0.7, 0.8, 0.9, 1.0):
                    m = sample_mape(va, p * sc)
                    rows.append(dict(dir=f"{d_tr}->{d_va}", split=split, alpha=alpha, scale=sc, MAPE=m))
                log(f"{d_tr}->{d_va} split={split!s:5} alpha={alpha:g} " + " ".join(f"s{r['scale']}:{r['MAPE']:.2f}" for r in rows[-4:])
                    + (f" | cut acc {acc:.3f}" if split else "") + f" | oracle {orc:.2f}")
    R = pd.DataFrame(rows); R.to_csv(f"{W}/v2_validate.csv", index=False)
    A = R.pivot_table(index=["split", "alpha", "scale"], columns="dir", values="MAPE"); A["mean"] = A.mean(1)
    print(A.sort_values("mean").head(10).round(2).to_string())
