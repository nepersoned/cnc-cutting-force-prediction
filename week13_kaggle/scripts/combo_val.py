"""Step 3: realistic two-way validation of level (v2 window model) × waveform (ACC_1 phase LightGBM).
Per source: the first file's first ~3.2 M samples (cache-aligned windows). Train ae → validate the other ae.
Compares, on the same samples: v2 level only vs level × waveform, with a global scale grid."""
import os, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq, lightgbm as lgb
from scipy.signal import butter, sosfiltfilt, hilbert
sys.argv = [sys.argv[0], "lib"]
exec(open("C:/Users/kevin/cnc_work/model_v1.py", encoding="utf-8").read().split('df = load_train()')[0])
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
FS = 6400; SRC = "C:/Users/kevin/OneDrive/Desktop/빅모팀플"

df = load_train(); df, S = add_feats(df)
LOGS = [f"log_{c}" for c in S if c.endswith(("_rms", "_std", "_p2p"))]
FEATS = LOGS + S + ["log_ae", "log_ap", "log_layer"]
LV = {}
for a in (7, 5):
    tr = df[df.ae == a]
    LV[a] = pd.Series(np.exp(ridge_fit(tr[FEATS].to_numpy(np.float64), np.log(tr.wmed.to_numpy()), 1e5)(df[FEATS].to_numpy(np.float64))),
                      index=pd.MultiIndex.from_arrays([df.src, df.file_no, df.win]))
log("level models done")


def band(x, f0, bw):
    return sosfiltfilt(butter(4, [f0 - bw, f0 + bw], btype="band", fs=FS, output="sos"), x)


def load_src(name, n_rg=3):
    pf = pq.ParquetFile(f"{SRC}/{name}.parquet")
    d = pf.read_row_groups(list(range(n_rg)), columns=["file_no", "Fx", "Fy", "Fz", "ACC_1"]).to_pandas()
    k = d.file_no.iloc[0]; d = d[d.file_no == k].reset_index(drop=True)
    n = len(d) // 3200 * 3200; d = d.iloc[:n]
    y = np.sqrt((d[["Fx", "Fy", "Fz"]].to_numpy(np.float64) ** 2).sum(1) / 3)
    u = np.unwrap(np.angle(hilbert(band(d.ACC_1.to_numpy(np.float64), 66.7, 8))))
    t = np.arange(3200); ph = np.empty_like(u)
    for s in range(0, n, 3200):
        a, b = np.polyfit(t, u[s:s + 3200], 1); ph[s:s + 3200] = a * t + b
    phi = np.mod(ph, 2 * np.pi)
    win = np.arange(n) // 640
    return pd.DataFrame({"src": name, "file_no": k, "win": win, "y": y, "phi": phi, "phi2": np.mod(2 * phi, 2 * np.pi)})


names = sorted(f.replace("_targets.parquet", "") for f in os.listdir(W) if f.endswith("_targets.parquet"))
DATA = {nm: load_src(nm) for nm in names}; log("raw loaded", {nm[5:10]: len(v) for nm, v in DATA.items()})
mape = lambda y, p: float(np.mean(np.abs(p - y) / y) * 100)
for a_tr, a_va in ((7, 5), (5, 7)):
    TR = pd.concat([v for nm, v in DATA.items() if cond_of(nm)[1] == a_tr], ignore_index=True)
    VA = pd.concat([v for nm, v in DATA.items() if cond_of(nm)[1] == a_va], ignore_index=True)
    for D, a in ((TR, a_tr), (VA, a_tr)):                       # level from the model trained on a_tr
        D["L"] = LV[a].reindex(pd.MultiIndex.from_arrays([D.src, D.file_no, D.win])).to_numpy()
    # waveform model: ratio to the TRUE window mean on the training ae (shape only), applied to predicted level
    TR["Lm"] = TR.groupby(["src", "win"]).y.transform("mean")
    cutw = TR.Lm > TR.groupby("src").Lm.transform(lambda s: s.quantile(0.4))
    idx = np.random.RandomState(0).choice(np.where(cutw)[0], min(int(cutw.sum()), 1_500_000), replace=False)
    m = lgb.train(dict(objective="mape", learning_rate=0.05, num_leaves=127, min_data_in_leaf=200, verbose=-1, num_threads=os.cpu_count()),
                  lgb.Dataset(TR.iloc[idx][["phi", "phi2"]], (TR.y / TR.Lm).iloc[idx]), 600)
    g = m.predict(VA[["phi", "phi2"]])
    # the waveform multiplies a window MEAN; v2 predicts a weighted median → ratio mean/wmed learned on train ae
    TR["Lw"] = TR.groupby(["src", "win"]).y.transform(lambda s: s.mean())
    for name, P in (("v2 수준만", VA.L.to_numpy()), ("v2 수준 × 파형", VA.L.to_numpy() * g)):
        res = {k: mape(VA.y.to_numpy(), P * k) for k in (0.5, 0.7, 0.9, 1.1, 1.3, 1.6, 2.0)}
        b = min(res, key=res.get)
        log(f"{a_tr}->{a_va} {name:12s} " + " ".join(f"s{k}:{v:.1f}" for k, v in res.items()) + f" | best {res[b]:.2f} @ {b}")
    true_mean = VA.groupby(["src", "win"]).y.transform("mean").to_numpy()
    log(f"{a_tr}->{a_va} (참고) 정답 수준 × 파형: {min(mape(VA.y.to_numpy(), true_mean * g * k) for k in (0.6, 0.8, 1.0, 1.2)):.2f}")
