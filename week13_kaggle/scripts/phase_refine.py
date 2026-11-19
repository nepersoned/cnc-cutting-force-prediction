"""Phase refinement for the revolution-locked force waveform.
Phase sources (all from ACC_1, revolution band ~66.7 Hz):
  inst   : raw Hilbert phase
  smooth : unwrapped phase smoothed with a moving average of 1 revolution (96 samples)
  lin640 : straight line fitted per 0.1 s window (constant speed)
  lin3200: straight line fitted per 0.5 s segment
  force  : phase of the force itself (upper bound for the template method)
Templates on phase φ: 64 bins (median ratio) or log-harmonic regression (K harmonics).
Level: oracle window mean (isolates the phase part). Train = 1st half of the file, test = 2nd half, cutting windows."""
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.signal import butter, sosfiltfilt, hilbert
FS = 6400
pf = pq.ParquetFile("C:/Users/kevin/OneDrive/Desktop/빅모팀플/4000_exp08_S4000_F400_ae5000u_ap3000u_6400Hz_merged.parquet")
d = pf.read_row_groups([0, 1, 2], columns=["file_no", "Fx", "Fy", "Fz", "ACC_1"]).to_pandas()
d = d[d.file_no == d.file_no.iloc[0]].reset_index(drop=True)
y = np.sqrt((d[["Fx", "Fy", "Fz"]].to_numpy(np.float64) ** 2).sum(1) / 3)
n = len(y) // 3200 * 3200; y = y[:n]; Y = y.reshape(-1, 640)
mean_l = Y.mean(1); cut = mean_l > np.percentile(mean_l, 60)
half = len(Y) // 2; tr = np.zeros(len(Y), bool); tr[:half] = True; te = ~tr & cut; trc = tr & cut
L = np.repeat(mean_l, 640).reshape(-1, 640)
mape = lambda Yt, P: float(np.mean(np.abs(P - Yt) / Yt) * 100)


def best_scale(Yt, P):
    s = np.exp(np.linspace(np.log(0.3), np.log(1.5), 30)); m = [mape(Yt, P * k) for k in s]
    return min(m), s[int(np.argmin(m))]


def band_phase(x, f0=66.7, bw=8):
    sos = butter(4, [f0 - bw, f0 + bw], btype="band", fs=FS, output="sos")
    return np.unwrap(np.angle(hilbert(sosfiltfilt(sos, x))))


def linfit(u, seg):
    out = np.empty_like(u); t = np.arange(seg)
    for s in range(0, len(u), seg):
        a, b = np.polyfit(t[: len(u[s:s + seg])], u[s:s + seg], 1); out[s:s + seg] = a * t[: len(u[s:s + seg])] + b
    return out


u = band_phase(d.ACC_1.to_numpy(np.float64)[:n])
uf = band_phase(y)
PH = {"inst": u, "smooth": pd.Series(u).rolling(96, center=True, min_periods=1).mean().to_numpy(),
      "lin640": linfit(u, 640), "lin3200": linfit(u, 3200), "force(upper)": uf}
R = Y / L
print("level only: %.2f" % best_scale(Y[te], L[te])[0])
for name, ph in PH.items():
    P2 = np.mod(ph, 2 * np.pi).reshape(-1, 640)
    nb = 64; bins = np.minimum((P2 / (2 * np.pi) * nb).astype(int), nb - 1)
    g = np.array([np.median(R[trc][bins[trc] == k]) for k in range(nb)])
    m_bin = best_scale(Y[te], (L * g[bins])[te])[0]
    res = [f"bins64 {m_bin:.2f}"]
    for K in (8, 16):
        X = np.column_stack([f(k * P2[trc].ravel()) for k in range(1, K + 1) for f in (np.cos, np.sin)])
        t = np.log(np.maximum(R[trc].ravel(), 1e-3))
        Xc = np.c_[np.ones(len(X)), X]; w = np.linalg.lstsq(Xc, t, rcond=None)[0]
        Xt = np.column_stack([f(k * P2[te].ravel()) for k in range(1, K + 1) for f in (np.cos, np.sin)])
        Pt = (L[te].ravel() * np.exp(np.c_[np.ones(len(Xt)), Xt] @ w)).reshape(-1, 640)
        res.append(f"harm{K} {best_scale(Y[te], Pt)[0]:.2f}")
    print(f"{name:13s}: " + " | ".join(res))
f_est = np.diff(PH['lin640'][:640 * 20]).mean() * FS / (2 * np.pi)
print(f"estimated rotation frequency from ACC_1: {f_est:.2f} Hz (expected 66.67)")
