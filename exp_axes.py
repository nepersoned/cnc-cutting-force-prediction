"""Per-axis model choice → resultant (week 12). Fres_rms = sqrt(Fx_rms^2 + Fy_rms^2 + Fz_rms^2) holds exactly.

python exp_axes.py <derived.parquet>
Reads results/ens_<model>@<axis>.parquet for model in {D, D_LGBM, I, I_EMA}, tries every per-axis assignment,
combines into Fres and scores it (CV_last, test overall / without exp08 / per condition).
"""
import itertools, os, sys
import numpy as np
import pandas as pd
import cnc_common as C

KEY = ["cond", "file_idx", "t"]
AX = ["Fx_rms", "Fy_rms", "Fz_rms"]
MODELS = ["D", "D_LGBM", "I", "I_EMA"]
truth = pd.read_parquet(sys.argv[1], columns=KEY + ["Fres_rms"] + AX)
P = None
for ax in AX:
    for m in MODELS:
        f = f"results/ens_{m}@{ax}.parquet"
        if not os.path.exists(f): continue
        d = pd.read_parquet(f).rename(columns={"pred": f"{m}@{ax}"})
        P = d if P is None else P.merge(d, on=KEY + ["part"])
P = P.merge(truth, on=KEY)
have = {ax: [m for m in MODELS if f"{m}@{ax}" in P] for ax in AX}
print("available:", have)
V, T = P[P.part == "val"], P[P.part == "test"]
k8 = (T.cond != "exp08").to_numpy()
rows = []
for combo in itertools.product(*[have[a] for a in AX]):
    pv = np.sqrt(sum(np.clip(V[f"{m}@{a}"].to_numpy(), 0, None) ** 2 for m, a in zip(combo, AX)))
    pt = np.sqrt(sum(np.clip(T[f"{m}@{a}"].to_numpy(), 0, None) ** 2 for m, a in zip(combo, AX)))
    yt = T.Fres_rms.to_numpy()
    a, b = C.metrics(yt, pt), C.metrics(yt[k8], pt[k8])
    r = dict(Fx=combo[0], Fy=combo[1], Fz=combo[2], CV_last=C.metrics(V.Fres_rms, pv)["RMSE"],
             ALL=a["RMSE"], ALL_R2=a["R2"], no08=b["RMSE"], no08_R2=b["R2"])
    for c in sorted(T.cond.unique()):
        m_ = (T.cond == c).to_numpy(); r[c] = C.metrics(yt[m_], pt[m_])["RMSE"]
    rows.append(r)
r = pd.DataFrame(rows); r.to_csv("results/axes.csv", index=False)
pd.set_option("display.width", 200)
print("\n== CV_last 순"); print(r.sort_values("CV_last").head(8).round(2).to_string(index=False))
print("\n== 전체 순"); print(r.sort_values("ALL").head(8).round(2).to_string(index=False))
print("\n== exp08 제외 순"); print(r.sort_values("no08").head(8).round(2).to_string(index=False))
# per-axis single-model scores
print("\n== 축별 단일 모델 테스트 RMSE (전체 / exp08 제외 / exp08)")
for ax in AX:
    for m in have[ax]:
        p = T[f"{m}@{ax}"].to_numpy(); y = T[ax].to_numpy()
        print(f"{ax:7s} {m:7s} {C.metrics(y, p)['RMSE']:7.2f} / {C.metrics(y[k8], p[k8])['RMSE']:6.2f} / {C.metrics(y[~k8], p[~k8])['RMSE']:7.2f}")
