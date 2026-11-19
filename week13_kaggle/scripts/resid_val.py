"""Ridge (log wmed) + LightGBM residual in log space, two-way validation, per-sample MAPE."""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
sys.argv = [sys.argv[0], "lib"]
exec(open("C:/Users/kevin/cnc_work/model_v1.py", encoding="utf-8").read().split('df = load_train()')[0])
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
df = load_train(); df, S = add_feats(df)
LOGS = [f"log_{c}" for c in S if c.endswith(("_rms", "_std", "_p2p"))]
FEATS = LOGS + S + ["log_ae", "log_ap", "log_layer"]
GB_FEATS = LOGS + ["log_layer"]                     # no raw condition values for the trees (they cannot extrapolate ae anyway)
rows = []
for a_tr, a_va in ((7, 5), (5, 7)):
    tr, va = df[df.ae == a_tr].reset_index(drop=True), df[df.ae == a_va].reset_index(drop=True)
    f = ridge_fit(tr[FEATS].to_numpy(np.float64), np.log(tr.wmed.to_numpy()), 1e5)
    lt, lv = f(tr[FEATS].to_numpy(np.float64)), f(va[FEATS].to_numpy(np.float64))
    r = np.log(tr.wmed.to_numpy()) - lt
    # inner early stopping: last 20% of each training file group by time
    inner = tr.groupby("src").win.transform(lambda s: s > s.quantile(0.8)).to_numpy()
    for obj in ("regression", "regression_l1"):
        m = lgb.train(dict(objective=obj, learning_rate=0.03, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.6,
                           bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=os.cpu_count()),
                      lgb.Dataset(tr.loc[~inner, GB_FEATS], r[~inner]), 2000,
                      valid_sets=[lgb.Dataset(tr.loc[inner, GB_FEATS], r[inner])], callbacks=[lgb.early_stopping(100, verbose=False)])
        corr = m.predict(va[GB_FEATS], num_iteration=m.best_iteration)
        for shrink in (0.0, 0.5, 1.0):
            for sc in (0.7, 0.8):
                mm = sample_mape(va, np.exp(lv + shrink * corr) * sc)
                rows.append(dict(dir=f"{a_tr}->{a_va}", obj=obj, shrink=shrink, scale=sc, MAPE=mm))
        log(f"{a_tr}->{a_va} {obj} ({m.best_iteration} trees): " + " ".join(f"k{r_['shrink']}/s{r_['scale']}:{r_['MAPE']:.2f}" for r_ in rows[-6:]))
R = pd.DataFrame(rows); A = R.pivot_table(index=["obj", "shrink", "scale"], columns="dir", values="MAPE"); A["mean"] = A.mean(1)
print(A.sort_values("mean").round(2).to_string())
