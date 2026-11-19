"""Idea 1: mechanistic milling waveform (2 flutes) driven by the ACC_1 revolution phase.
Tooth angle θ_j = φ_acc + δ + jπ. In cut when θ_j ∈ engagement arc (up or down milling) of width arccos(1 − 2ae/D).
Force per tooth ∝ (sin θ_j + b) inside the arc (chip thickness fz·sin θ plus edge term), tooth ratio r for runout, floor ε outside.
Parameters (D, δ, mode, b, r, ε) are fitted on ONE ae by grid search (MAPE, oracle window-mean level),
then the same parameters generate the waveform for the OTHER ae (only ae changes) → two-way physics transfer test."""
import glob, re, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.signal import butter, sosfiltfilt, hilbert
FS = 6400; t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
bp = lambda x, lo, hi: sosfiltfilt(butter(4, [lo, hi], btype="band", fs=FS, output="sos"), x)
SC = np.exp(np.linspace(np.log(0.4), np.log(2.0), 9))


def load(f):
    d = pq.ParquetFile(f).read_row_groups([1, 2], columns=["file_no", "Fx", "Fy", "Fz", "ACC_1"]).to_pandas()
    k = d.file_no.iloc[0]; g = d[d.file_no == k]; n = len(g) // 3200 * 3200; g = g.iloc[:n]
    y = np.sqrt((g[["Fx", "Fy", "Fz"]].to_numpy(np.float64) ** 2).sum(1) / 3)
    u = np.unwrap(np.angle(hilbert(bp(g.ACC_1.to_numpy(np.float64), 58, 75))))
    t = np.arange(3200); ph = np.empty_like(u)
    for s in range(0, n, 3200):
        a, b = np.polyfit(t, u[s:s + 3200], 1); ph[s:s + 3200] = a * t + b
    L = np.repeat(y.reshape(-1, 640).mean(1), 640)
    cut = L > np.percentile(L, 60)
    idx = np.where(cut)[0][::20]                                   # subsample cutting samples
    w = np.repeat(np.arange(len(y) // 640), 640)[idx]; return y[idx], ph[idx], L[idx], np.unique(w, return_inverse=True)[1]


DATA = {}
for f in sorted(glob.glob("C:/Users/kevin/OneDrive/Desktop/빅모팀플/4000_exp*_merged.parquet")):
    ae, ap = (int(v) / 1000 for v in re.search(r"ae(\d+)u_ap(\d+)u", f).groups())
    DATA[(ae, ap)] = load(f)
log("loaded", {k: len(v[0]) for k, v in DATA.items()})


def wave(ph, ae, D, delta, mode, b, r, eps):
    arc = np.arccos(np.clip(1 - 2 * ae / D, -1, 1))
    st, ex = (0.0, arc) if mode == "up" else (np.pi - arc, np.pi)
    g = np.zeros_like(ph)
    for j, amp in ((0, 1.0), (1, r)):
        th = np.mod(ph + delta + j * np.pi, 2 * np.pi)
        inc = (th >= st) & (th <= ex)
        g += np.where(inc, amp * (np.sin(th) + b), 0.0)
    return np.maximum(g, 0) + eps


def score(key, params):
    y, ph, L, w = DATA[key]
    g = wave(ph, key[0], *params)
    gm = (np.bincount(w, g) / np.bincount(w))[w]          # normalise waveform to window mean 1
    p = L * g / gm
    return min(np.mean(np.abs(p * k - y) / y) for k in SC) * 100


def level_only(key):
    y, ph, L, w = DATA[key]
    return min(np.mean(np.abs(L * k - y) / y) for k in SC) * 100


GRID = [(D, dl, mode, b, r, eps) for D in (8, 10, 12, 14, 16, 20) for dl in np.linspace(0, 2 * np.pi, 36, endpoint=False)
        for mode in ("up", "down") for b in (0.0, 0.2) for r in (0.8, 1.0, 1.25) for eps in (0.02, 0.08)]
log("grid size", len(GRID))
for a_tr, a_te in ((7, 5), (5, 7)):
    keys_tr = [k for k in DATA if k[0] == a_tr]; keys_te = [k for k in DATA if k[0] == a_te]
    sc = []
    for P in GRID:
        sc.append(np.mean([score(k, P) for k in keys_tr]))
    best = GRID[int(np.argmin(sc))]
    log(f"fit on ae{a_tr}: best D={best[0]} δ={np.degrees(best[1]):.0f}° {best[2]} b={best[3]} r={best[4]} ε={best[5]} → train MAPE {min(sc):.2f}"
        f" (level only {np.mean([level_only(k) for k in keys_tr]):.2f})")
    for k in keys_te:
        log(f"   apply to ae{k[0]:.0f} ap{k[1]:.0f}: physics waveform {score(k, best):.2f} | level only {level_only(k):.2f}")
