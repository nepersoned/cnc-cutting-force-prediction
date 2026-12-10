"""Sample-level LightGBM (objective=mape) on [log L, physics shape sh, phase, q, ap] -- cross-ae validation vs G."""
import numpy as np, lightgbm as lgb
exec(open("shape_ceiling.py").read().split("H = {}")[0])
def feats(d):
    ph = d["ph"]; return np.c_[np.log(d["L"]), d["sh"], np.cos(2*ph), np.sin(2*ph), np.cos(4*ph), np.sin(4*ph), d["q"], d["cond"]]
def G(d):
    k = np.where(d["cond"] == 0, .75, .5); t = np.where(d["on"], d["sh"] ** k, 1.0); return d["L"] * t
for tr, te in (("5to7", "7to5"), ("7to5", "5to7")):
    # NB: tr file = level trained on other ae, applied to this ae -> its rows are 'cross-ae' predictions too
    a, b = D[tr], D[te]; ya, yb = a["y"].astype(np.float64), b["y"].astype(np.float64)
    m = lgb.LGBMRegressor(objective="mape", n_estimators=150, learning_rate=0.1, num_leaves=63, min_child_samples=2000, subsample=0.5, subsample_freq=1, verbose=-1)
    sel = np.random.default_rng(1).random(len(ya)) < 0.3; print("rows", sel.sum(), flush=True)
    m.fit(feats(a)[sel], ya[sel]); print("fit done", flush=True)
    p = m.predict(feats(b)); g = G(b)
    for c in (0, 1):
        mm = b["cond"] == c; on = b["on"]
        def best(pp):
            tot = 0
            for o in (True, False):
                k = mm & (on == o); tot += min(mape(yb[k], pp[k] * s) for s in np.arange(0.3, 2.5, 0.08)) * k.sum()
            return tot / mm.sum()
        print(f"train {tr} -> test {te} ap{3 if c==0 else 1}: G(best scales) {best(g):.2f} | LGB raw {mape(yb[mm], p[mm]):.2f} best-scaled {best(p):.2f}", flush=True)
