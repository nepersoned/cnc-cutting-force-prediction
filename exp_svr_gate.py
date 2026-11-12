"""Gate check: Linear SVR vs Ridge on the base features, Fres_rms only (week 12)."""
import time
import numpy as np
from sklearn.svm import LinearSVR
from sklearn.preprocessing import StandardScaler
import cnc_common as C

df = C.load()
FEATS = C.sensor_feats(df) + C.COND_FEATS + C.CTX_FEATS
Y = "Fres_rms"
tr = (df.split == "train").to_numpy(); te = ~tr
fit = tr & ~df.is_last_train.to_numpy(); val = df.is_last_train.to_numpy()
no8 = (df.cond != "exp08").to_numpy()
y = df[Y].to_numpy()


def run(mfit, mpred, c):
    sx = StandardScaler().fit(df.loc[mfit, FEATS]); ym, ys = y[mfit].mean(), y[mfit].std()
    m = LinearSVR(C=c, epsilon=0.0, dual=True, max_iter=3000, tol=1e-3, random_state=0)
    m.fit(sx.transform(df.loc[mfit, FEATS]), (y[mfit] - ym) / ys)
    return m.predict(sx.transform(df.loc[mpred, FEATS])) * ys + ym


t0 = time.time(); sc = {}
for c in (0.01, 0.1, 1.0):
    sc[c] = C.metrics(y[val], run(fit, val, c))["RMSE"]
    print(f"C={c} CV_last {sc[c]:.2f} {time.time()-t0:.0f}s", flush=True)
c = min(sc, key=sc.get); p = run(tr, te, c)
a, b = C.metrics(y[te], p), C.metrics(y[te & no8], p[no8[te]])
print(f">>> LinearSVR [기본] C={c}: CV_last {sc[c]:.2f} | ALL {a['RMSE']:.2f} (R2 {a['R2']:.3f}) | no08 {b['RMSE']:.2f} (R2 {b['R2']:.3f})  {time.time()-t0:.0f}s", flush=True)
