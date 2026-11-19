"""Step 2: realistic two-way validation — v2 level prediction × physics waveform (down milling).
Physics parameters are fitted on the training ae only (r range widened), applied to the other ae.
Waveform applied only where the predicted level says 'cutting' (top part of the predicted level within the file)."""
import os, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.optimize import minimize
sys.argv = [sys.argv[0], "lib"]
exec(open("C:/Users/kevin/cnc_work/model_v1.py", encoding="utf-8").read().split('df = load_train()')[0])
mech = open("C:/Users/kevin/cnc_work/mech2.py", encoding="utf-8").read()
exec(mech.split("DATA = {}")[0])                                        # load(), template(), helpers
exec("def template" + mech.split("def template")[1].split("def score")[0])  # template()
exec("def score" + mech.split("def score")[1].split("def level_only")[0])  # score()
exec("def fit" + mech.split("def fit")[1].split("fmt = lambda")[0].replace("(0.4, 1.6)", "(0.0, 1.6)"))
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
SRC = "C:/Users/kevin/OneDrive/Desktop/빅모팀플"

# physics data (cutting subsample) for fitting
DATA = {}
import glob, re as _re
for f in sorted(glob.glob(f"{SRC}/4000_exp*_merged.parquet")):
    ae, ap = (int(v) / 1000 for v in _re.search(r"ae(\d+)u_ap(\d+)u", f).groups())
    DATA[(ae, ap)] = load(f)
PHYS = {}
for a in (7, 5):
    P, v = fit([k for k in DATA if k[0] == a], "down"); PHYS[a] = P
    log(f"physics fit ae{a}: D={P[0]:.1f} m={P[1]:.2f} r={P[3]:.2f} ε={P[4]:.3f} δ1={np.degrees(P[6])%360:.0f} δ3={np.degrees(P[7])%360:.0f} → {v:.2f}")
P, v = fit(list(DATA), "down"); PHYS["joint"] = P
log(f"physics JOINT: D={P[0]:.1f} m={P[1]:.2f} r={P[3]:.2f} ε={P[4]:.3f} δ1={np.degrees(P[6])%360:.0f} δ3={np.degrees(P[7])%360:.0f} → {v:.2f}")
import json; json.dump({str(k): [float(x) for x in p] for k, p in PHYS.items()}, open(f"{W}/phys_params.json", "w"))

# level model (v2 settings) per training ae
df = load_train(); df, S = add_feats(df)
LOGS = [f"log_{c}" for c in S if c.endswith(("_rms", "_std", "_p2p"))]
FEATS = LOGS + S + ["log_ae", "log_ap", "log_layer"]
LV = {a: pd.Series(np.exp(ridge_fit(df[df.ae == a][FEATS].to_numpy(np.float64), np.log(df[df.ae == a].wmed.to_numpy()), 1e5)(df[FEATS].to_numpy(np.float64))),
                   index=pd.MultiIndex.from_arrays([df.src, df.file_no, df.win])) for a in (7, 5)}


def full(name, n_rg=3):
    pf = pq.ParquetFile(f"{SRC}/{name}.parquet")
    d = pf.read_row_groups(list(range(n_rg)), columns=["file_no", "Fx", "Fy", "Fz", "ACC_1"]).to_pandas()
    k = d.file_no.iloc[0]; d = d[d.file_no == k].reset_index(drop=True); n = len(d) // 3200 * 3200; d = d.iloc[:n]
    y = np.sqrt((d[["Fx", "Fy", "Fz"]].to_numpy(np.float64) ** 2).sum(1) / 3)
    u = np.unwrap(np.angle(hilbert(bp(d.ACC_1.to_numpy(np.float64), 58, 75))))
    t = np.arange(3200); ph = np.empty_like(u)
    for s in range(0, n, 3200):
        a, b = np.polyfit(t, u[s:s + 3200], 1); ph[s:s + 3200] = a * t + b
    return dict(src=name, k=k, y=y, ph=np.mod(ph, 2 * np.pi), win=np.arange(n) // 640)


names = sorted(f.replace("_targets.parquet", "") for f in os.listdir(W) if f.endswith("_targets.parquet"))
FULL = {nm: full(nm) for nm in names}; log("full loaded")
mape = lambda y, p: float(np.mean(np.abs(p - y) / y) * 100)
for a_tr, a_te in ((7, 5), (5, 7)):
    Pp = PHYS[a_tr]
    for nm in [n for n in names if cond_of(n)[1] == a_te]:
        F = FULL[nm]; _, ae, ap = cond_of(nm)
        Lw = LV[a_tr].reindex(pd.MultiIndex.from_arrays([np.full(len(F["win"]), nm), np.full(len(F["win"]), F["k"]), F["win"]])).to_numpy()
        D_, m_, b_, r_, eps_, sig_, d1, d3 = Pp
        T = template(ae, D_, m_, b_, r_, eps_, sig_, "down")
        g = T[(np.mod(F["ph"] + (d1 if ap == 1 else d3), 2 * np.pi) / (2 * np.pi) * GRIDN).astype(int) % GRIDN]
        gm = (np.bincount(F["win"], g) / np.bincount(F["win"]))[F["win"]]
        shape = g / gm
        y = F["y"]
        res = {}
        for q in (0.3,):                              # apply waveform where predicted level is above this file quantile
            on = Lw > np.quantile(Lw, q) if q > 0 else np.ones(len(Lw), bool)
            for kw in (1.0,):
                P = Lw * np.where(on, shape, 1.0)
                SS = np.exp(np.linspace(np.log(0.3), np.log(3), 25)); vv = [mape(y, P * s) for s in SS]; res[q] = (min(vv), SS[int(np.argmin(vv))])
        SS = np.exp(np.linspace(np.log(0.3), np.log(3), 25)); bv = [mape(y, Lw * s) for s in SS]; base = (min(bv), SS[int(np.argmin(bv))])
        log(f"{a_tr}->{a_te} ae{ae:.0f} ap{ap:.0f}: level only {base[0]:.2f} @s{base[1]:.2f} | ×physics q0.3 {res[0.3][0]:.2f} @s{res[0.3][1]:.2f}")
