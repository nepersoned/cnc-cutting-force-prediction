"""Ensemble of saved CV_last / test predictions (week 12). Target Fres_rms.

python exp_ensemble2.py <derived.parquet> [model ...]
Reads results/ens_<model>.parquet (columns cond, file_idx, t, part, pred) and results/ens_ridge_tcn_derived.parquet
(adds 'D+TCN'). Combination weights are chosen on CV_last only; test is reported overall, without exp08, per condition.
"""
import glob, itertools, os, sys
import numpy as np
import pandas as pd
from scipy.optimize import nnls
import cnc_common as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
KEY = ["cond", "file_idx", "t"]
truth = pd.read_parquet(sys.argv[1], columns=KEY + ["Fres_rms", "split", "is_last_train"])
truth = truth[(truth.split == "test") | truth.is_last_train].copy()
truth["part"] = np.where(truth.split == "test", "test", "val")
P = truth.set_index(KEY + ["part"])[["Fres_rms"]]
for f in sorted(glob.glob(f"{OUT}/ens_*.parquet")):
    name = os.path.basename(f)[4:-8]
    d = pd.read_parquet(f)
    if name.startswith("ridge_tcn"):
        P = P.join(d.set_index(KEY + ["part"])[["ridge_tcn"]].rename(columns={"ridge_tcn": "D+TCN"}))
    else:
        P = P.join(d.set_index(KEY + ["part"])[["pred"]].rename(columns={"pred": name.replace("_", "+", 1) if name.startswith("D_") else name}))
P = P.reset_index()
models = [c for c in P.columns if c not in KEY + ["part", "Fres_rms"]]
if len(sys.argv) > 2: models = [m for m in models if m in sys.argv[2:]]
print("models:", models, "| missing:", P[models].isna().sum().to_dict())
V, T = P[P.part == "val"], P[P.part == "test"]
yv, yt = V.Fres_rms.to_numpy(), T.Fres_rms.to_numpy()
k8 = (T.cond != "exp08").to_numpy()
rows = []


def show(name, pv, pt):
    a, b = C.metrics(yt, pt), C.metrics(yt[k8], pt[k8])
    per = {c: C.metrics(yt[(T.cond == c).to_numpy()], pt[(T.cond == c).to_numpy()])["RMSE"] for c in sorted(T.cond.unique())}
    rows.append(dict(combo=name, CV_last=C.metrics(yv, pv)["RMSE"], ALL=a["RMSE"], ALL_R2=a["R2"], no08=b["RMSE"], no08_R2=b["R2"], **per))


for m in models:
    show(m, V[m].to_numpy(), T[m].to_numpy())
for k in (2, 3):
    for combo in itertools.combinations(models, k):
        Xv, Xt = V[list(combo)].to_numpy(), T[list(combo)].to_numpy()
        show(" + ".join(combo) + " | 평균", Xv.mean(1), Xt.mean(1))
        w, _ = nnls(Xv, yv); w = w / w.sum() if w.sum() > 0 else np.full(k, 1 / k)
        show(" + ".join(combo) + f" | 가중 {np.round(w, 2).tolist()}", Xv @ w, Xt @ w)
        show(" + ".join(combo) + " | max", Xv.max(1), Xt.max(1))

r = pd.DataFrame(rows); r.to_csv(f"{OUT}/ensemble.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
print("\n== CV_last 순 상위 15"); print(r.sort_values("CV_last").head(15).round(2).to_string(index=False))
print("\n== 전체(ALL) 순 상위 10"); print(r.sort_values("ALL").head(10).round(2).to_string(index=False))
print("\n== exp08 제외 순 상위 10"); print(r.sort_values("no08").head(10).round(2).to_string(index=False))
