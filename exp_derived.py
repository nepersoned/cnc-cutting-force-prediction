"""Ridge and Linear SVR on the 1,372 derived features (week 12). TCN: exp_tcn.py --prepared derived.parquet --featfile ...

python exp_derived.py <derived.parquet> [ridge] [svr]
Hyper-parameters on CV_last. Prints/saves each model as soon as it finishes → results/derived_<model>.csv
"""
import os, sys, time
import numpy as np
import pandas as pd
import cnc_common as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
src = sys.argv[1]
which = [a for a in sys.argv[2:]] or ["ridge", "svr"]
df = pd.read_parquet(src)
FEATS = open(src + ".feats.txt", encoding="utf-8").read().split()
Y = "Fres_rms"
tr_m = (df.split == "train").to_numpy(); te_m = ~tr_m
fit_m = tr_m & ~df.is_last_train.to_numpy(); val_m = df.is_last_train.to_numpy()
no8 = (df.cond != "exp08").to_numpy()
y = df[Y].to_numpy(np.float64)
te = df[te_m].reset_index(drop=True)
print("features:", len(FEATS), flush=True)


def save(name, p, extra):
    rr = C.report(te, {Y: p}, name)
    m8 = C.metrics(y[te_m][no8[te_m]], p[no8[te_m]])
    rr.append(dict(model=name, target=Y, cond="exp08 제외", **m8))
    pd.DataFrame(rr).assign(**extra).to_csv(f"{OUT}/derived_{name}.csv", index=False)
    a = rr[0]
    print(f">>> {name}: CV_last {extra['CV_last']:.2f} | ALL {a['RMSE']:.2f} (R2 {a['R2']:.3f}) | no08 {m8['RMSE']:.2f} (R2 {m8['R2']:.3f}) | {extra}", flush=True)
    np.save(f"{OUT}/derived_pred_{name}.npy", p)


def std(mask):
    X = df.loc[mask, FEATS].to_numpy(np.float64)
    return X, X.mean(0), X.std(0) + 1e-12


if "ridge" in which:
    t0 = time.time()
    def gram(mask):
        X, mu, sd = std(mask); Z = (X - mu) / sd; ym = y[mask].mean()
        return Z.T @ Z, Z.T @ (y[mask] - ym), mu, sd, ym
    G, b, mu, sd, ym = gram(fit_m)
    Zv = (df.loc[val_m, FEATS].to_numpy(np.float64) - mu) / sd
    sc = {}
    for a in np.logspace(-3, 5, 17):
        w = np.linalg.solve(G + a * np.eye(len(b)), b)
        sc[a] = C.metrics(y[val_m], Zv @ w + ym)["RMSE"]
    a = min(sc, key=sc.get)
    G, b, mu, sd, ym = gram(tr_m)
    w = np.linalg.solve(G + a * np.eye(len(b)), b)
    p = ((df.loc[te_m, FEATS].to_numpy(np.float64) - mu) / sd) @ w + ym
    save("Ridge", p, dict(CV_last=sc[a], alpha=a, sec=round(time.time() - t0)))
    pd.DataFrame({"feature": FEATS, "coef_std": w}).to_csv(f"{OUT}/derived_ridge_coef.csv", index=False)

if "svr" in which:
    from sklearn.svm import LinearSVR
    t0 = time.time()
    Xf, mu, sd = std(fit_m); Zf = ((Xf - mu) / sd).astype(np.float32); del Xf
    Zv = ((df.loc[val_m, FEATS].to_numpy(np.float64) - mu) / sd).astype(np.float32)
    ym, ys = y[fit_m].mean(), y[fit_m].std()
    sc = {}
    for c in (0.001, 0.01, 0.1):
        m = LinearSVR(C=c, epsilon=0.0, dual=True, max_iter=5000, tol=1e-3, random_state=0).fit(Zf, (y[fit_m] - ym) / ys)
        sc[c] = C.metrics(y[val_m], m.predict(Zv) * ys + ym)["RMSE"]
        print(f"  SVR C={c} CV_last {sc[c]:.2f} {time.time()-t0:.0f}s", flush=True)
    c = min(sc, key=sc.get); del Zf
    Xt, mu, sd = std(tr_m); Zt = ((Xt - mu) / sd).astype(np.float32); del Xt
    ym, ys = y[tr_m].mean(), y[tr_m].std()
    m = LinearSVR(C=c, epsilon=0.0, dual=True, max_iter=5000, tol=1e-3, random_state=0).fit(Zt, (y[tr_m] - ym) / ys)
    p = m.predict(((df.loc[te_m, FEATS].to_numpy(np.float64) - mu) / sd).astype(np.float32)) * ys + ym
    save("LinearSVR", p, dict(CV_last=sc[c], C=c, sec=round(time.time() - t0)))
