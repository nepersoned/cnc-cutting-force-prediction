"""Extrapolation-degree gate (week 12): I weight grows with cum_pass / (max training cum_pass of the condition).

python exp_gate2.py <derived.parquet>
w = clip((ext - a) / (b - a), 0, 1), ext = cum_pass / max train cum_pass. a, b fixed a priori (no tuning on test).
"""
import sys
import numpy as np
import pandas as pd
import cnc_common as C

KEY = ["cond", "file_idx", "t"]
src = pd.read_parquet(sys.argv[1], columns=KEY + ["Fres_rms", "cum_pass", "split"])
mx = src[src.split == "train"].groupby("cond").cum_pass.max()
src["ext"] = src.cum_pass / src.cond.map(mx)
d = pd.read_parquet("results/ens_D_LGBM.parquet").rename(columns={"pred": "D"})
i = pd.read_parquet("results/ens_I_EMA.parquet").rename(columns={"pred": "I"})
T = d.merge(i, on=KEY + ["part"]).merge(src, on=KEY)
T = T[T.part == "test"].reset_index(drop=True)
print(T.groupby("cond").ext.agg(["min", "max"]).round(2).to_string())
yt, k8 = T.Fres_rms.to_numpy(), (T.cond != "exp08").to_numpy()


def show(name, w):
    p = (1 - w) * T.D.to_numpy() + w * T.I.to_numpy()
    a, b = C.metrics(yt, p), C.metrics(yt[k8], p[k8])
    per = " ".join(f"{c}:{C.metrics(yt[(T.cond == c).to_numpy()], p[(T.cond == c).to_numpy()])['RMSE']:.1f}" for c in sorted(T.cond.unique()))
    sh = " ".join(f"{c}:{w[(T.cond == c).to_numpy()].mean():.2f}" for c in sorted(T.cond.unique()))
    print(f"{name:22s} ALL {a['RMSE']:6.2f} (R2 {a['R2']:.3f}) | no08 {b['RMSE']:6.2f} (R2 {b['R2']:.3f}) | {per} | I w {sh}")


show("D+LGBM", np.zeros(len(T)))
for a_, b_ in [(1.0, 1.5), (1.0, 2.0), (1.2, 1.6), (1.3, 1.7), (1.4, 1.6), (1.4, 1.8)]:
    show(f"ext ramp {a_}-{b_}", np.clip((T.ext.to_numpy() - a_) / (b_ - a_), 0, 1))
