"""Linear SVR vs Ridge (week 12).

python exp_linear.py
Feature sets: base (sensor stats + ae, ap + cum_pass, t) and +interaction (sensor x ae, sensor x ap).
Hyper-parameters (Ridge alpha, LinearSVR C/epsilon) picked on CV_last. Target standardized for SVR.
Scores: all test files, test without exp08, and per condition → results/linear.csv
"""
import os, time
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR
import cnc_common as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
df = C.load()
BASE = C.sensor_feats(df)
for c in BASE:
    df[f"{c}*ae"], df[f"{c}*ap"] = df[c] * df.ae, df[c] * df.ap
INTER = [f"{c}*{k}" for c in BASE for k in ("ae", "ap")]
FSETS = {"기본": BASE + C.COND_FEATS + C.CTX_FEATS, "+상호작용": BASE + INTER + C.COND_FEATS + C.CTX_FEATS}

tr_m = (df.split == "train").to_numpy(); te_m = ~tr_m
fit_m = tr_m & ~df.is_last_train.to_numpy(); val_m = df.is_last_train.to_numpy()
te = df[te_m].reset_index(drop=True)


def ridge(p): return make_pipeline(StandardScaler(), Ridge(alpha=p))
def lsvr(p):
    c, eps = p
    return TransformedTargetRegressor(make_pipeline(StandardScaler(), LinearSVR(C=c, epsilon=eps, loss="epsilon_insensitive",
                                      dual=True, max_iter=20000, tol=1e-4, random_state=0)),
                                      transformer=StandardScaler())


MODELS = {"Ridge": (ridge, list(np.logspace(-3, 3, 13))),
          "LinearSVR": (lsvr, [(c, e) for c in (0.01, 0.1, 1.0) for e in (0.0, 0.1)])}

rows = []
for fname, feats in FSETS.items():
    for mname, (mk, grid) in MODELS.items():
        p = {}
        for y in C.ALL_TARGETS:
            t0 = time.time()
            score = {g: C.metrics(df.loc[val_m, y], mk(g).fit(df.loc[fit_m, feats], df.loc[fit_m, y]).predict(df.loc[val_m, feats]))["RMSE"] for g in grid}
            best = min(score, key=score.get)
            p[y] = mk(best).fit(df.loc[tr_m, feats], df.loc[tr_m, y]).predict(df.loc[te_m, feats])
            print(f"{mname:9s} {fname:6s} {y:9s} best={best} CV_last {score[best]:.2f} {time.time()-t0:.0f}s", flush=True)
        name = f"{mname} [{fname}]"
        rows += C.report(te, p, name)
        no8 = (te.cond != "exp08").to_numpy()
        rows += [dict(model=name, target=y, cond="exp08 제외", **C.metrics(te[y].to_numpy()[no8], v[no8])) for y, v in p.items()]

r = pd.DataFrame(rows); r.to_csv(f"{OUT}/linear.csv", index=False)
f = r[r.target == "Fres_rms"]
print("\nFres_rms RMSE"); print(f.pivot_table(index="model", columns="cond", values="RMSE").round(1))
print("\nFres_rms R2"); print(f.pivot_table(index="model", columns="cond", values="R2").round(3))
print("\nALL RMSE by target"); print(r[r.cond == "ALL"].pivot_table(index="model", columns="target", values="RMSE").round(2))
