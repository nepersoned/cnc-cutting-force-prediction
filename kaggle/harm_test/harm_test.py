"""Per-window rotation-synchronous harmonic amplitudes (k=1..8 x f_rot, using ACC_1 phase) of ACC_1, ACC_2 and motor-current
magnitudes (spindle, X, Y, Z). Training: all files of the 4 parquet sources. Output harm_train.parquet keyed (src,file_no,win)."""
import sys, time, glob, os, numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.signal import butter, sosfiltfilt, hilbert
t0 = time.time(); FS = 6400; KH = 8
sos = butter(4, [58, 75], btype="band", fs=FS, output="sos")
GRP = {"SpC": "Spindle_C", "XC": "X_Current", "YC": "Y_Current", "ZC": "Z_Current"}
def file_feats(acc1, acc2, mags, nwin):
    n = len(acc1); u = np.unwrap(np.angle(hilbert(sosfiltfilt(sos, acc1))))
    ph = np.empty(n); tt = np.arange(3200)
    for a in range(0, n, 3200):
        seg = u[a:a + 3200]; c = np.polyfit(tt[:len(seg)], seg, 1); ph[a:a + len(seg)] = np.polyval(c, tt[:len(seg)])
    nu = nwin * 640; ph = ph[:nu]; win = np.arange(nu) // 640
    E = np.exp(-1j * np.outer(ph, np.arange(1, KH + 1)))              # nu × KH
    out = {}
    for nm, x in [("A1", acc1), ("A2", acc2)] + list(mags.items()):
        x = x[:nu].astype(np.float64); x = x - (np.bincount(win, x) / 640)[win]
        Z = np.stack([np.bincount(win, (x * E[:, k]).real, nwin) + 1j * np.bincount(win, (x * E[:, k]).imag, nwin) for k in range(KH)], 1) / 640
        for k in range(KH): out[f"h_{nm}_{k+1}"] = np.log(np.abs(Z[:, k]) + 1e-9)
    return pd.DataFrame(out)
SRCDIR = os.path.dirname(sorted(glob.glob("/kaggle/input/**/Sensors_test/*.parquet", recursive=True))[0])
res = []
for path in sorted(glob.glob(f"{SRCDIR}/*.parquet")):
    name = os.path.basename(path).replace(".parquet", "")
    t = pq.read_table(path, columns=["file_no", "ACC_1", "ACC_2"]); fno = t.column("file_no").to_numpy()
    a1 = t.column("ACC_1").to_numpy().astype(np.float64); a2 = t.column("ACC_2").to_numpy().astype(np.float32); del t
    MAG = {}
    for k, g in GRP.items():
        tg = pq.read_table(path, columns=[f"{g}_R", f"{g}_S", f"{g}_T"])
        MAG[k] = np.sqrt(sum(tg.column(c).to_numpy().astype(np.float32) ** 2 for c in tg.column_names) * (2 / 3)); del tg
    starts = np.r_[0, np.where(np.diff(fno) != 0)[0] + 1, len(fno)]
    for s_, e_ in zip(starts[:-1], starts[1:]):
        nwin = (e_ - s_) // 640
        f = file_feats(a1[s_:e_], a2[s_:e_], {k: v[s_:e_] for k, v in MAG.items()}, nwin)
        f.insert(0, "win", np.arange(nwin)); f.insert(0, "file_no", fno[s_]); f.insert(0, "src", name); res.append(f)
        print(f"[{time.time()-t0:.0f}s]", name[:12], fno[s_], nwin, flush=True)
pd.concat(res).to_parquet("/kaggle/working/harm_test.parquet", index=False); print("done")
