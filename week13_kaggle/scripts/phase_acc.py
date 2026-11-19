"""Tooth phase from ACC_1 (band-pass around 133 Hz → Hilbert phase), then template y ≈ level × g(phase).
g is learned on the first half of the file (cutting windows), evaluated on the second half.
Levels: oracle window mean (to isolate the phase part); MAPE with the best global scale for each method."""
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.signal import butter, sosfiltfilt, hilbert
FS = 6400
pf = pq.ParquetFile("C:/Users/kevin/OneDrive/Desktop/빅모팀플/4000_exp08_S4000_F400_ae5000u_ap3000u_6400Hz_merged.parquet")
cols = ["file_no", "Fx", "Fy", "Fz", "ACC_1", "ACC_2", "Spindle_C_R", "Spindle_C_S", "Spindle_C_T"]
d = pf.read_row_groups([0, 1, 2], columns=cols).to_pandas()
d = d[d.file_no == d.file_no.iloc[0]].reset_index(drop=True)
y = np.sqrt((d[["Fx", "Fy", "Fz"]].to_numpy(np.float64) ** 2).sum(1) / 3)
n = len(y) // 640 * 640; y = y[:n]; Y = y.reshape(-1, 640)
mean_l = Y.mean(1); cut = mean_l > np.percentile(mean_l, 60)
half = len(Y) // 2; tr = np.zeros(len(Y), bool); tr[:half] = True; te = ~tr & cut; trc = tr & cut
mape = lambda Yt, P: float(np.mean(np.abs(P - Yt) / Yt) * 100)


def best_scale(Yt, P):
    s = np.exp(np.linspace(np.log(0.2), np.log(2), 40))
    m = [mape(Yt, P * k) for k in s]; return min(m), s[int(np.argmin(m))]


L = np.repeat(mean_l, 640).reshape(-1, 640)
print("level only (oracle window mean × best scale): %.2f (s=%.2f)" % best_scale(Y[te], L[te]))
for ch in ("ACC_1", "ACC_2"):
    x = d[ch].to_numpy(np.float64)[:n]
    for f0, bw, mult in ((133.3, 15, 1), (66.7, 8, 2)):           # tooth band, or revolution band (phase ×2 → tooth units)
        sos = butter(4, [f0 - bw, f0 + bw], btype="band", fs=FS, output="sos")
        ph = np.mod(np.angle(hilbert(sosfiltfilt(sos, x))), 2 * np.pi).reshape(-1, 640)
        for nb in (16, 32, 64):
            bins = np.minimum((ph / (2 * np.pi) * nb).astype(int), nb - 1)
            R = Y / L
            g = np.array([np.median(R[trc][bins[trc] == k]) if (bins[trc] == k).any() else 1 for k in range(nb)])
            P = L * g[bins]
            m, s = best_scale(Y[te], P[te])
            print(f"{ch} band {f0:.0f}Hz bins {nb}: template MAPE {m:.2f} (s={s:.2f}), g {g.min():.2f}..{g.max():.2f}")
# upper bound: perfect phase from the force itself (one revolution earlier)
prev = np.r_[np.full(96, np.nan), y[:-96]].reshape(-1, 640)
ok = te[:, None] & ~np.isnan(prev)
print("upper bound y(t-96) as prediction (cutting, 2nd half): %.2f" % mape(Y[ok], prev[ok]))
