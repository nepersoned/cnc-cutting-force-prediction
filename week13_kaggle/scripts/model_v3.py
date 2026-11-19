"""v3 experiments: how to represent the machining condition for ae extrapolation. Two-way validation (ae7→ae5, ae5→ae7)."""
import sys, time
import numpy as np, pandas as pd
sys.argv = [sys.argv[0], "lib"]
exec(open("C:/Users/kevin/cnc_work/model_v1.py", encoding="utf-8").read().split('df = load_train()')[0])
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
df = load_train(); df, S = add_feats(df)
LOGS = [f"log_{c}" for c in S if c.endswith(("_rms", "_std", "_p2p"))]
KEY = ["log_ACC_1_rms", "log_ACC_1_std", "log_Spindle_C_R_rms", "log_X_Current_R_rms", "log_Y_Current_R_rms", "log_Z_Current_3p_rms"]
for c in KEY: df[f"{c}*log_ae"] = df[c] * df.log_ae
V = {
    "현재 (센서 + log ae, ap, 층)": LOGS + S + ["log_ae", "log_ap", "log_layer"],
    "조건 변수 없음 (센서 + 층)": LOGS + S + ["log_layer"],
    "log ap만 (ae 제거)": LOGS + S + ["log_ap", "log_layer"],
    "log 센서만 + 조건": LOGS + ["log_ae", "log_ap", "log_layer"],
    "현재 + 센서×log ae": LOGS + S + ["log_ae", "log_ap", "log_layer"] + [f"{c}*log_ae" for c in KEY],
    "누적층 제거": LOGS + S + ["log_ae", "log_ap"],
}
rows = []
for name, feats in V.items():
    for alpha in (1e4, 1e5, 1e6):
        res = {}
        for a_tr, a_va in ((7, 5), (5, 7)):
            tr, va = df[df.ae == a_tr].reset_index(drop=True), df[df.ae == a_va].reset_index(drop=True)
            p = np.exp(ridge_fit(tr[feats].to_numpy(np.float64), np.log(tr.wmed.to_numpy()), alpha)(va[feats].to_numpy(np.float64)))
            for sc in (0.7, 0.8, 0.9):
                res[(a_tr, sc)] = sample_mape(va, p * sc)
        for sc in (0.7, 0.8, 0.9):
            r = dict(variant=name, alpha=alpha, scale=sc, v75=res[(7, sc)], v57=res[(5, sc)]); r["mean"] = (r["v75"] + r["v57"]) / 2
            rows.append(r)
        b = min((r for r in rows[-3:]), key=lambda r: r["mean"])
        log(f"{name:28s} a={alpha:g}  best scale {b['scale']}: 7→5 {b['v75']:.2f} | 5→7 {b['v57']:.2f} | mean {b['mean']:.2f}")
R = pd.DataFrame(rows); R.to_csv(f"{W}/v3_validate.csv", index=False)
print(R.sort_values("mean").head(8).round(2).to_string(index=False))
