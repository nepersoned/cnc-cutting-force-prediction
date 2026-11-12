"""Ensemble of the two best Ridge models (week 12): D (interaction + rolling, linear target) and I (log target).

python exp_ensemble.py <prepared.parquet>
Weights / stacker fitted on CV_last predictions (models trained on the fit files), then applied to the test
predictions of models refitted on all training files.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import cnc_common as C

df = pd.read_parquet(sys.argv[1]).sort_values(["cond", "file_idx", "t"]).reset_index(drop=True)
BASE = C.sensor_feats(df); CTX = C.COND_FEATS + C.CTX_FEATS
new = {}
for c in BASE:
    new[f"{c}*ae"], new[f"{c}*ap"] = df[c] * df.ae, df[c] * df.ap
    r = df.groupby("group")[c].transform(lambda s: s.rolling(10, min_periods=1).mean())
    new[f"{c}_r10"], new[f"{c}_r10*ae"], new[f"{c}_r10*ap"] = r, r * df.ae, r * df.ap
df = pd.concat([df, pd.DataFrame(new)], axis=1)
df["log_ae"], df["log_ap"] = np.log(df.ae), np.log(df.ap)
INTER = [f"{c}*{k}" for c in BASE for k in ("ae", "ap")]
R10 = [f"{c}_r10" for c in BASE]; R10I = [f"{c}_r10*{k}" for c in BASE for k in ("ae", "ap")]
MODELS = {"D": (BASE + INTER + R10 + R10I + CTX, False), "I": (BASE + INTER + R10 + ["log_ae", "log_ap"] + CTX, True)}

Y = "Fres_rms"; y = df[Y].to_numpy()
tr = (df.split == "train").to_numpy(); te = ~tr
fit = tr & ~df.is_last_train.to_numpy(); val = df.is_last_train.to_numpy()
no8 = (df.cond != "exp08").to_numpy()


def fp(feats, log, mf, mp, a):
    m = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(df.loc[mf, feats], np.log(y[mf]) if log else y[mf])
    p = m.predict(df.loc[mp, feats]); return np.exp(p) if log else p


P_val, P_te = {}, {}
for k, (feats, log) in MODELS.items():
    sc = {a: C.metrics(y[val], fp(feats, log, fit, val, a))["RMSE"] for a in np.logspace(-3, 3, 13)}
    a = min(sc, key=sc.get)
    P_val[k], P_te[k] = fp(feats, log, fit, val, a), fp(feats, log, tr, te, a)
    print(k, "alpha", a, "CV_last", round(sc[a], 2), flush=True)

yt, k8 = y[te], no8[te]
def show(name, pv, pt):
    a, b = C.metrics(yt, pt), C.metrics(yt[k8], pt[k8])
    print(f"{name:28s} CV_last {C.metrics(y[val], pv)['RMSE']:6.2f} | ALL {a['RMSE']:6.2f} (R2 {a['R2']:.3f}) | no08 {b['RMSE']:6.2f} (R2 {b['R2']:.3f})", flush=True)
    for c in sorted(df.cond.unique()):
        m = (df.cond[te] == c).to_numpy()
        print(f"{'':28s}   {c}: {C.metrics(yt[m], pt[m])['RMSE']:6.2f}", end="")
    print()

show("D 단독", P_val["D"], P_te["D"]); show("I 단독", P_val["I"], P_te["I"])
show("평균 0.5D+0.5I", (P_val["D"] + P_val["I"]) / 2, (P_te["D"] + P_te["I"]) / 2)
show("기하평균", np.sqrt(np.clip(P_val["D"], 1, None) * P_val["I"]), np.sqrt(np.clip(P_te["D"], 1, None) * P_te["I"]))
ws = np.linspace(0, 1, 21)
w = min(ws, key=lambda w: C.metrics(y[val], w * P_val["D"] + (1 - w) * P_val["I"])["RMSE"])
show(f"가중 w_D={w:.2f} (CV_last)", w * P_val["D"] + (1 - w) * P_val["I"], w * P_te["D"] + (1 - w) * P_te["I"])
for w in (0.25, 0.75):
    show(f"가중 w_D={w:.2f} (고정)", w * P_val["D"] + (1 - w) * P_val["I"], w * P_te["D"] + (1 - w) * P_te["I"])
S = LinearRegression().fit(np.c_[P_val["D"], P_val["I"]], y[val])
show(f"스택 {S.coef_.round(2)}", S.predict(np.c_[P_val["D"], P_val["I"]]), S.predict(np.c_[P_te["D"], P_te["I"]]))
mx_v, mx_t = np.maximum(P_val["D"], P_val["I"]), np.maximum(P_te["D"], P_te["I"])
show("max(D, I)", mx_v, mx_t)
