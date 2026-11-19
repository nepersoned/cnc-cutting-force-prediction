"""Diagnostics: is the per-sample target periodic with tool rotation, and can motor phase track it?
1) autocorrelation of y inside cutting windows at tooth (≈48) and revolution (≈96) lags
2) spectra: dominant frequencies of y, spindle current, spindle voltage
3) template test: y ≈ level × g(phase bin), g learned on other windows of the same file, phase from motor (Clarke angle)
   and from a pure clock (sample index mod period) for comparison."""
import numpy as np, pandas as pd, pyarrow.parquet as pq
FS = 6400
pf = pq.ParquetFile("C:/Users/kevin/OneDrive/Desktop/빅모팀플/4000_exp08_S4000_F400_ae5000u_ap3000u_6400Hz_merged.parquet")
cols = ["file_no", "Fx", "Fy", "Fz", "Spindle_C_R", "Spindle_C_S", "Spindle_C_T", "Spindle_V_R", "Spindle_V_S", "Spindle_V_T", "ACC_1", "ACC_2"]
d = pf.read_row_groups([0, 1, 2], columns=cols).to_pandas()
d = d[d.file_no == d.file_no.iloc[0]].reset_index(drop=True)
y = np.sqrt((d[["Fx", "Fy", "Fz"]].to_numpy(np.float64) ** 2).sum(1) / 3)
n = len(y) // 640 * 640; y = y[:n]; Y = y.reshape(-1, 640)
lvl = np.sqrt((Y ** 2).mean(1)); cut = lvl > np.percentile(lvl, 60)
print("samples", n, "cutting windows", cut.sum())

# 1) autocorrelation inside cutting windows
def acf(x, lags):
    x = x - x.mean(); v = (x * x).mean()
    return [float((x[:-L] * x[L:]).mean() / v) for L in lags]
lags = [12, 24, 36, 48, 72, 96, 144, 192]
A = np.mean([acf(w, lags) for w in Y[cut][:400]], 0)
print("ACF of y in cutting windows:", dict(zip(lags, np.round(A, 3))))

# 2) spectra
def peaks(x, k=6):
    x = x - x.mean(); P = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2; f = np.fft.rfftfreq(len(x), 1 / FS)
    i = np.argsort(P[1:])[::-1][:k] + 1; return sorted(np.round(f[i], 1).tolist())
seg = slice(int(np.argmax(cut)) * 640, int(np.argmax(cut)) * 640 + 6400 * 2)
print("y peaks (Hz):", peaks(y[seg]))
for c in ["Spindle_C_R", "Spindle_V_R", "ACC_1"]:
    print(f"{c} peaks (Hz):", peaks(d[c].to_numpy(np.float64)[seg]))

# 3) template with motor phase (Clarke angle of current and of voltage) vs plain clock
def clarke(prefix):
    R, S, T = (d[f"{prefix}_{p}"].to_numpy(np.float64)[:n] for p in "RST")
    a = R - (S + T) / 2; b = (S - T) * np.sqrt(3) / 2
    return np.mod(np.arctan2(b, a), 2 * np.pi)
def mape(Yt, P): return float(np.mean(np.abs(P - Yt) / Yt) * 100)
def wmed(w):
    o = np.argsort(w, 1); s = np.take_along_axis(w, o, 1); cw = np.cumsum(1 / s, 1)
    return s[np.arange(len(s)), (cw < cw[:, -1:] / 2).sum(1)]
base = np.repeat(wmed(Y), 640).reshape(-1, 640)
print("oracle window level (all windows):", round(mape(Y, base), 2), "| cutting only:", round(mape(Y[cut], base[cut]), 2))
half = len(Y) // 2
for name, ph in [("current angle", clarke("Spindle_C")), ("voltage angle", clarke("Spindle_V")),
                 ("clock mod 48", (np.arange(n) % 48) / 48 * 2 * np.pi), ("clock mod 96", (np.arange(n) % 96) / 96 * 2 * np.pi)]:
    PH = ph.reshape(-1, 640); nb = 32
    bins = np.minimum((PH / (2 * np.pi) * nb).astype(int), nb - 1)
    # g(bin) = median of y / window level, learned on first half cutting windows, applied to second half
    ratio = Y / np.maximum(base, 1e-9)
    tr = np.zeros(len(Y), bool); tr[:half] = True
    g = np.array([np.median(ratio[tr & cut][bins[tr & cut] == k]) if (bins[tr & cut] == k).any() else 1.0 for k in range(nb)])
    P = base * g[bins]
    te = ~tr & cut
    print(f"{name:14s}: template MAPE (2nd half, cutting) {mape(Y[te], P[te]):.2f}  vs level only {mape(Y[te], base[te]):.2f}  | g range {g.min():.2f}-{g.max():.2f}")
