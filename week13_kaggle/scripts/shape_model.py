"""Adaptive waveform: y/L = f(phase, window context) with LightGBM (MAPE objective).
Phase = ACC_1 revolution-band Hilbert phase with a 0.5 s linear fit. Level L = oracle window mean (isolates the shape part).
Train = 1st half of the file, test = 2nd half (cutting windows)."""
import os, time
import numpy as np, pandas as pd, pyarrow.parquet as pq, lightgbm as lgb
from scipy.signal import butter, sosfiltfilt, hilbert
FS = 6400; t0 = time.time()
pf = pq.ParquetFile("C:/Users/kevin/OneDrive/Desktop/빅모팀플/4000_exp08_S4000_F400_ae5000u_ap3000u_6400Hz_merged.parquet")
d = pf.read_row_groups([0, 1, 2], columns=["file_no", "Fx", "Fy", "Fz", "ACC_1", "ACC_2", "Spindle_C_R"]).to_pandas()
d = d[d.file_no == d.file_no.iloc[0]].reset_index(drop=True)
y = np.sqrt((d[["Fx", "Fy", "Fz"]].to_numpy(np.float64) ** 2).sum(1) / 3)
n = len(y) // 3200 * 3200; y = y[:n]; Y = y.reshape(-1, 640)
mean_l = Y.mean(1); cut = mean_l > np.percentile(mean_l, 60)
nw = len(Y); half = nw // 2
mape = lambda yt, p: float(np.mean(np.abs(p - yt) / yt) * 100)


def band(x, f0, bw):
    return sosfiltfilt(butter(4, [f0 - bw, f0 + bw], btype="band", fs=FS, output="sos"), x)


acc = d.ACC_1.to_numpy(np.float64)[:n]
u = np.unwrap(np.angle(hilbert(band(acc, 66.7, 8))))
t = np.arange(3200); ph = np.empty_like(u)
for s in range(0, n, 3200):
    a, b = np.polyfit(t, u[s:s + 3200], 1); ph[s:s + 3200] = a * t + b
phi = np.mod(ph, 2 * np.pi)
env133 = np.abs(hilbert(band(acc, 133.3, 15)))                      # tooth-band envelope of ACC_1
L = np.repeat(mean_l, 640)
wid = np.repeat(np.arange(nw), 640)
# position inside a cutting run (entry/exit): windows since run start / until run end
run = np.cumsum(np.r_[1, np.diff(cut.astype(int)) != 0]); r = pd.Series(run)
since = r.groupby(run).cumcount().to_numpy(); until = r.groupby(run).cumcount(ascending=False).to_numpy()
F = pd.DataFrame({"phi": phi, "phi2": np.mod(2 * phi, 2 * np.pi), "logL": np.log(L),
                  "acc_env_rel": env133 / (np.repeat(pd.Series(env133).groupby(wid).transform("mean").to_numpy().reshape(-1, 640)[:, 0], 640) + 1e-9),
                  "since": np.repeat(since, 640), "until": np.repeat(until, 640)})
cut_s = np.repeat(cut, 640); trm = cut_s & (wid < half); tem = cut_s & (wid >= half)
ratio = y / L
print("level only (best scale):", min(mape(y[tem], L[tem] * k) for k in np.linspace(0.2, 1.2, 21)))
prev = np.r_[np.full(96, np.nan), y[:-96]]; ok = tem & ~np.isnan(prev)
print("upper bound y(t-96):", round(mape(y[ok], prev[ok]), 2))
rs = np.random.RandomState(0); idx = np.where(trm)[0]; idx = rs.choice(idx, min(len(idx), 1_500_000), replace=False)
for feats in (["phi"], ["phi", "phi2"], ["phi", "phi2", "logL"], ["phi", "phi2", "logL", "since", "until"], list(F.columns)):
    m = lgb.train(dict(objective="mape", learning_rate=0.05, num_leaves=127, min_data_in_leaf=200, verbose=-1, num_threads=os.cpu_count()),
                  lgb.Dataset(F.iloc[idx][feats], ratio[idx]), 600)
    p = L[tem] * m.predict(F.loc[tem, feats])
    print(f"{str(feats):60s} template MAPE {mape(y[tem], p):.2f}  [{time.time()-t0:.0f}s]", flush=True)
