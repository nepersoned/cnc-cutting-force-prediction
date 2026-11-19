"""Two-way validation of temporal smoothing of window predictions (centered rolling median/mean in log space, within file)."""
import sys, time
import numpy as np, pandas as pd
sys.argv = [sys.argv[0], "lib"]
exec(open("C:/Users/kevin/cnc_work/model_v1.py", encoding="utf-8").read().split('df = load_train()')[0])
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
df = load_train(); df, S = add_feats(df)
LOGS = [f"log_{c}" for c in S if c.endswith(("_rms", "_std", "_p2p"))]
FEATS = LOGS + S + ["log_ae", "log_ap", "log_layer"]
rows = []
for a_tr, a_va in ((7, 5), (5, 7)):
    tr, va = df[df.ae == a_tr].reset_index(drop=True), df[df.ae == a_va].reset_index(drop=True)
    lp = ridge_fit(tr[FEATS].to_numpy(np.float64), np.log(tr.wmed.to_numpy()), 1e5)(va[FEATS].to_numpy(np.float64))
    g = va.src + "#" + va.file_no.astype(str)
    for k in (1, 3, 5, 11, 21, 51):
        for how in ("mean", "median"):
            if k == 1 and how == "median": continue
            s = pd.Series(lp).groupby(g.to_numpy()).transform(lambda x: getattr(x.rolling(k, center=True, min_periods=1), how)()).to_numpy()
            for sc in (0.7, 0.8):
                m = sample_mape(va, np.exp(s) * sc)
                rows.append(dict(dir=f"{a_tr}->{a_va}", k=k, how=how, scale=sc, MAPE=m))
        log(f"{a_tr}->{a_va} k={k}: " + " ".join(f"{r['how']}/{r['scale']}:{r['MAPE']:.2f}" for r in rows if r['dir'] == f'{a_tr}->{a_va}' and r['k'] == k))
R = pd.DataFrame(rows); A = R.pivot_table(index=["k", "how", "scale"], columns="dir", values="MAPE"); A["mean"] = A.mean(1)
print(A.sort_values("mean").head(8).round(2).to_string())
