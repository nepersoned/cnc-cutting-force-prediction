"""Tests for the waveform-transfer problem across conditions.
(A) Diagnosis: phase offset between force and ACC_1 (revolution band) per file / condition — is it stable?
(B) Idea 2: Wiener filter (signed ACC_1, ACC_2 lags, band 20–1500 Hz) → force waveform, trained on one ae, applied to the other.
(C) Idea 3: synchronous average — per window, fold ACC_1 by phase; does the folded ACC waveform track the folded force waveform?
Level is the oracle window mean here so only the waveform part is judged; metric: per-sample MAPE with best scale."""
import glob, os, re, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.signal import butter, sosfiltfilt, hilbert
FS = 6400; t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
mape = lambda y, p: float(np.mean(np.abs(p - y) / y) * 100)
bp = lambda x, lo, hi: sosfiltfilt(butter(4, [lo, hi], btype="band", fs=FS, output="sos"), x)


def best(y, p):
    return min(mape(y, p * k) for k in np.exp(np.linspace(np.log(0.2), np.log(3), 30)))


def load(f, rgs=(1, 2)):
    d = pq.ParquetFile(f).read_row_groups(list(rgs), columns=["file_no", "Fx", "Fy", "Fz", "ACC_1", "ACC_2"]).to_pandas()
    out = []
    for k, g in d.groupby("file_no", sort=False):
        n = len(g) // 3200 * 3200
        if n < 64000: continue
        g = g.iloc[:n]
        y = np.sqrt((g[["Fx", "Fy", "Fz"]].to_numpy(np.float64) ** 2).sum(1) / 3)
        out.append((k, y, g.ACC_1.to_numpy(np.float64), g.ACC_2.to_numpy(np.float64)))
    return out


DATA = {}
for f in sorted(glob.glob("C:/Users/kevin/OneDrive/Desktop/빅모팀플/4000_exp*_merged.parquet")):
    ae, ap = (int(v) / 1000 for v in re.search(r"ae(\d+)u_ap(\d+)u", f).groups())
    DATA[(ae, ap)] = load(f)
log("loaded", {k: [len(x[1]) for x in v] for k, v in DATA.items()})

# (A) phase offset force vs ACC (revolution band), per 0.5 s segment in cutting
print("\n(A) force − ACC_1 phase offset (revolution band), circular mean ± spread per file")
for key, files in DATA.items():
    for k, y, a1, a2 in files:
        pf = np.angle(hilbert(bp(y - y.mean(), 58, 75))); pa = np.angle(hilbert(bp(a1, 58, 75)))
        lvl = pd.Series(y).rolling(640, center=True, min_periods=1).mean().to_numpy(); cut = lvl > np.percentile(lvl, 60)
        dphi = np.angle(np.exp(1j * (pf - pa)))[cut]
        seg = dphi[: len(dphi) // 3200 * 3200].reshape(-1, 3200)
        segm = np.angle(np.exp(1j * seg).mean(1))
        R = np.abs(np.exp(1j * seg).mean(1)).mean()
        print(f"  ae{key[0]:.0f} ap{key[1]:.0f} file {k}: offset {np.degrees(np.angle(np.exp(1j*dphi).mean())):7.1f}°  segment spread {np.degrees(np.std(np.unwrap(segm))):6.1f}°  lock R={R:.2f}")

# (B) Wiener filter across conditions
print("\n(B) Wiener filter ACC → force (signed lags), cross-condition")
LAGS = np.arange(-48, 49, 2)


def design(a1, a2):
    x1, x2 = bp(a1, 20, 1500), bp(a2, 20, 1500)
    cols = [np.roll(x1, L) for L in LAGS] + [np.roll(x2, L) for L in LAGS]
    return np.column_stack(cols)


def wiener_eval(train_keys, test_keys):
    Xs, ts = [], []
    for key in train_keys:
        for k, y, a1, a2 in DATA[key]:
            lvl = pd.Series(y).rolling(640, center=True, min_periods=1).mean().to_numpy(); cut = lvl > np.percentile(lvl, 60)
            X = design(a1, a2) / lvl[:, None] ** 0          # raw
            idx = np.where(cut)[0][::7]
            Xs.append(np.c_[X[idx] / (np.abs(X[idx]).mean(1, keepdims=True) + 1e-9)]); ts.append(y[idx] / lvl[idx])
    X = np.vstack(Xs); t = np.concatenate(ts)
    A = np.c_[np.ones(len(X)), X]; w = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ t)
    res = []
    for key in test_keys:
        for k, y, a1, a2 in DATA[key]:
            lvl = pd.Series(y).rolling(640, center=True, min_periods=1).mean().to_numpy(); cut = lvl > np.percentile(lvl, 60)
            X = design(a1, a2); Xn = X / (np.abs(X).mean(1, keepdims=True) + 1e-9)
            g = np.maximum(np.c_[np.ones(len(Xn)), Xn] @ w, 0.02)
            res.append((best(y[cut], lvl[cut]), best(y[cut], (lvl * g)[cut])))
    return np.mean(res, 0)


for tr_ae, te_ae in ((7, 5), (5, 7)):
    trk = [k for k in DATA if k[0] == tr_ae]; tek = [k for k in DATA if k[0] == te_ae]
    a, b = wiener_eval(trk, tek)
    log(f"  {tr_ae}->{te_ae}: level only {a:.2f} | level × Wiener waveform {b:.2f}")
    a, b = wiener_eval(tek, tek)
    log(f"  {te_ae}->{te_ae} (same cond, in-sample check): level only {a:.2f} | level × Wiener waveform {b:.2f}")

# (C) synchronous average: within each window fold ACC_1 and y by ACC phase into 32 bins → correlation of shapes
print("\n(C) folded (synchronous average) shapes: corr(force shape, ACC_1 shape) per condition")
for key, files in DATA.items():
    cs = []
    for k, y, a1, a2 in files:
        pa = np.mod(np.unwrap(np.angle(hilbert(bp(a1, 58, 75)))), 2 * np.pi)
        b = np.minimum((pa / (2 * np.pi) * 32).astype(int), 31)
        for s in range(0, len(y) - 640, 640 * 10):
            yy, aa, bb = y[s:s + 640], np.abs(bp(a1, 100, 1500)[s:s + 640]), b[s:s + 640]
            if yy.mean() < np.percentile(y, 60): continue
            fy = np.bincount(bb, yy, 32) / np.maximum(np.bincount(bb, None, 32), 1)
            fa = np.bincount(bb, aa, 32) / np.maximum(np.bincount(bb, None, 32), 1)
            if fy.std() > 0 and fa.std() > 0: cs.append(np.corrcoef(fy, fa)[0, 1])
    print(f"  ae{key[0]:.0f} ap{key[1]:.0f}: mean corr {np.mean(cs):.2f} (n={len(cs)})")
log("done")
