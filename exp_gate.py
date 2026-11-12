"""Gated ensemble (week 12): use I+EMA instead of D+LGBM when I/D exceeds a threshold learned on CV_last rows.

python exp_gate.py <derived.parquet>
The threshold tau is a percentile of the I/D ratio on the CV_last file (in-range data, no sudden change),
so no test information is used. Ratio optionally smoothed inside each file (past windows only).
"""
import sys
import numpy as np
import pandas as pd
import cnc_common as C

KEY = ["cond", "file_idx", "t"]
truth = pd.read_parquet(sys.argv[1], columns=KEY + ["Fres_rms"])
d = pd.read_parquet("results/ens_D_LGBM.parquet").rename(columns={"pred": "D"})
i = pd.read_parquet("results/ens_I_EMA.parquet").rename(columns={"pred": "I"})
P = d.merge(i, on=KEY + ["part"]).merge(truth, on=KEY).sort_values(["part"] + KEY).reset_index(drop=True)
P["r"] = P.I / P.D
V, T = P[P.part == "val"].copy(), P[P.part == "test"].copy()
print("I/D on CV_last:  p50 %.3f  p90 %.3f  p95 %.3f  p99 %.3f  max %.3f" % tuple(np.percentile(V.r, [50, 90, 95, 99, 100])))
print("I/D on test   :  p50 %.3f  p90 %.3f  p95 %.3f  p99 %.3f  max %.3f" % tuple(np.percentile(T.r, [50, 90, 95, 99, 100])))
print("I/D test median by cond/pass:"); print(T.groupby(["cond", "file_idx"]).r.median().round(3).unstack(0).to_string())

yt, k8 = T.Fres_rms.to_numpy(), (T.cond != "exp08").to_numpy()
def show(name, p, share):
    a, b = C.metrics(yt, p), C.metrics(yt[k8], p[k8])
    per = " ".join(f"{c}:{C.metrics(yt[(T.cond == c).to_numpy()], p[(T.cond == c).to_numpy()])['RMSE']:.1f}" for c in sorted(T.cond.unique()))
    sh = " ".join(f"{c}:{share[(T.cond == c).to_numpy()].mean():.2f}" for c in sorted(T.cond.unique()))
    print(f"{name:32s} ALL {a['RMSE']:6.2f} (R2 {a['R2']:.3f}) | no08 {b['RMSE']:6.2f} (R2 {b['R2']:.3f}) | {per} | I share {sh}")

show("D+LGBM", T.D.to_numpy(), np.zeros(len(T)))
show("I+EMA", T.I.to_numpy(), np.ones(len(T)))
for smooth in (1, 50, 300):
    if smooth > 1:
        for X in (V, T):
            X["rs"] = X.groupby(["cond", "file_idx"]).r.transform(lambda s: s.ewm(span=smooth, adjust=False).mean())
    else:
        V["rs"], T["rs"] = V.r, T.r
    for q in (95, 99, 99.9, 100):
        tau = np.percentile(V.rs, q)
        g = (T.rs > tau).to_numpy()
        show(f"hard q{q} tau={tau:.3f} sm={smooth}", np.where(g, T.I, T.D), g.astype(float))
        w = np.clip((T.rs.to_numpy() - tau) / (0.15 * tau), 0, 1)            # soft ramp over +15 %
        show(f"soft q{q} tau={tau:.3f} sm={smooth}", (1 - w) * T.D + w * T.I, w)
