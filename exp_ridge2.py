"""Ridge feature combinations, round 2 (week 12). Goal: lower Fres_rms test RMSE.

python exp_ridge2.py [--prepared path]
Combines the round-1 winners (condition interaction, 1 s rolling mean, log) and physics-based scaling.
Scores: CV_last, test ALL, test without exp08, per condition → results/ridge2.csv
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import cnc_common as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
PREP = sys.argv[sys.argv.index("--prepared") + 1] if "--prepared" in sys.argv else ""
df = (pd.read_parquet(PREP) if PREP else C.load(spec=True)).sort_values(["cond", "file_idx", "t"]).reset_index(drop=True)
BASE, SPECF = C.sensor_feats(df), C.extra_feats(df)
CTX = C.COND_FEATS + C.CTX_FEATS
new = {}
for c in BASE:
    new[f"{c}*ae"], new[f"{c}*ap"] = df[c] * df.ae, df[c] * df.ap
    new[f"{c}*aeap"] = df[c] * df.ae * df.ap
    new[f"log_{c}"] = np.sign(df[c]) * np.log1p(np.abs(df[c]))
    g = df.groupby("group")[c]
    new[f"{c}_r10"] = g.transform(lambda s: s.rolling(10, min_periods=1).mean())
    new[f"{c}_r50"] = g.transform(lambda s: s.rolling(50, min_periods=1).mean())
df = pd.concat([df, pd.DataFrame(new)], axis=1)
df["aeap"], df["log_ae"], df["log_ap"] = df.ae * df.ap, np.log(df.ae), np.log(df.ap)
for c in BASE:
    df[f"{c}_r10*ae"], df[f"{c}_r10*ap"] = df[f"{c}_r10"] * df.ae, df[f"{c}_r10"] * df.ap
INTER = [f"{c}*{k}" for c in BASE for k in ("ae", "ap")]
INTER3 = INTER + [f"{c}*aeap" for c in BASE]
LOGF = [f"log_{c}" for c in BASE]
R10, R50 = [f"{c}_r10" for c in BASE], [f"{c}_r50" for c in BASE]
R10I = [f"{c}_r10*{k}" for c in BASE for k in ("ae", "ap")]

tr_m = (df.split == "train").to_numpy(); te_m = ~tr_m
fit_m = tr_m & ~df.is_last_train.to_numpy(); val_m = df.is_last_train.to_numpy()
te = df[te_m].reset_index(drop=True)
ALPHAS = np.logspace(-3, 3, 13)

# target transforms: (forward, inverse)
IDT = (lambda y, d: y, lambda p, d: p)
LOG = (lambda y, d: np.log(y), lambda p, d: np.exp(p))
NORM = (lambda y, d: y / d.aeap.to_numpy(), lambda p, d: p * d.aeap.to_numpy())     # force per unit ae*ap

V = {
    "A 기준": (BASE + CTX, IDT),
    "B 상호작용": (BASE + INTER + CTX, IDT),
    "C 상호작용 + 이동평균1s": (BASE + INTER + R10 + CTX, IDT),
    "D C + 이동평균 상호작용": (BASE + INTER + R10 + R10I + CTX, IDT),
    "E C + 이동평균5s": (BASE + INTER + R10 + R50 + CTX, IDT),
    "F C + ae·ap 3중 상호작용": (BASE + INTER3 + R10 + ["aeap"] + CTX, IDT),
    "G C + 주파수": (BASE + INTER + R10 + SPECF + CTX, IDT),
    "H log 타깃 + log feature + 이동평균": (LOGF + BASE + R10 + ["log_ae", "log_ap"] + C.CTX_FEATS, LOG),
    "I log 타깃 + C": (BASE + INTER + R10 + ["log_ae", "log_ap"] + CTX, LOG),
    "J 타깃/(ae·ap) + C": (BASE + INTER + R10 + CTX, NORM),
}

rows = []
for name, (feats, (fw, inv)) in V.items():
    for y in C.ALL_TARGETS:
        def fp(mf, mp, a):
            d = df[mf]
            m = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(d[feats], fw(d[y].to_numpy(), d))
            return inv(m.predict(df.loc[mp, feats]), df[mp])
        sc = {a: C.metrics(df.loc[val_m, y], fp(fit_m, val_m, a))["RMSE"] for a in ALPHAS}
        a = min(sc, key=sc.get)
        p = fp(tr_m, te_m, a)
        rows += [dict(r, CV_last=sc[a], n_feat=len(feats)) for r in C.report(te, {y: p}, name)]
        no8 = (te.cond != "exp08").to_numpy()
        rows.append(dict(model=name, target=y, cond="exp08 제외", CV_last=sc[a], n_feat=len(feats), **C.metrics(te[y].to_numpy()[no8], p[no8])))
    r = pd.DataFrame(rows); f = r[(r.model == name) & (r.target == "Fres_rms")].set_index("cond")
    print(f"{name:32s} n={len(feats):4d}  CV_last {f.CV_last.iloc[0]:6.2f} | ALL {f.RMSE['ALL']:6.2f} (R2 {f.R2['ALL']:.3f}) | no08 {f.RMSE['exp08 제외']:6.2f} (R2 {f.R2['exp08 제외']:.3f})", flush=True)

r = pd.DataFrame(rows); r.to_csv(f"{OUT}/ridge2.csv", index=False)
f = r[r.target == "Fres_rms"]
print(f.pivot_table(index="model", columns="cond", values="RMSE").round(1).to_string())
print(r[r.cond == "ALL"].pivot_table(index="model", columns="target", values="RMSE").round(2).to_string())
