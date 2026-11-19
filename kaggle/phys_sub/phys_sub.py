"""Kaggle v3: per-sample prediction = window level (v2 log-Ridge, uploaded) × physics waveform (ACC_1 phase, ae=3) × scale.
Waveform only on windows whose predicted level is above the file's 30 % quantile (cutting gate)."""
import glob, json, os, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.signal import butter, sosfiltfilt, hilbert
t0 = time.time(); FS = 6400; GRIDN = 360; TH = np.linspace(0, 2 * np.pi, GRIDN, endpoint=False)
SCALE = float(os.environ.get("SCALE", "1.1")); GATE_Q = 0.3
find = lambda pat: glob.glob(f"/kaggle/input/**/{pat}", recursive=True)
LEV = pd.read_parquet(find("test_level.parquet")[0])
P = json.load(open(find("phys_params.json")[0]))["joint"]
D_, m_, b_, r_, eps_, sig_, d1, d3 = P


def template(ae):
    arc = np.arccos(np.clip(1 - 2 * ae / D_, -1, 1)); st, ex = np.pi - arc, np.pi       # down milling
    g = np.zeros(GRIDN)
    for j, amp in ((0, 1.0), (1, r_)):
        th = np.mod(TH + j * np.pi, 2 * np.pi); inc = (th >= st) & (th <= ex)
        g += np.where(inc, amp * (np.clip(np.sin(th), 0, None) ** m_ + b_), 0.0)
    g = np.maximum(g, 0) + eps_
    k = np.exp(-0.5 * (np.minimum(np.arange(GRIDN), GRIDN - np.arange(GRIDN)) * 2 * np.pi / GRIDN / sig_) ** 2)
    return np.maximum(np.real(np.fft.ifft(np.fft.fft(g) * np.fft.fft(k / k.sum()))), 1e-4)


sos = butter(4, [58, 75], btype="band", fs=FS, output="sos")
out = []
for path in sorted(find("Sensors_test/*.parquet")):
    name = os.path.basename(path).replace(".parquet", "")
    lev = LEV[LEV.src == name]; ae, ap = lev.ae.iloc[0], lev.ap.iloc[0]
    T = template(ae); delta = d1 if ap == 1 else d3
    t = pq.read_table(path, columns=["file_no", "ACC_1"]); fno = t.column("file_no").to_numpy(); acc = t.column("ACC_1").to_numpy().astype(np.float64)
    starts = np.r_[0, np.where(np.diff(fno) != 0)[0] + 1, len(fno)]
    for s, e in zip(starts[:-1], starts[1:]):
        k = fno[s]; n = e - s
        u = np.unwrap(np.angle(hilbert(sosfiltfilt(sos, acc[s:e]))))
        ph = np.empty(n); tt = np.arange(3200)
        for a in range(0, n, 3200):
            seg = u[a:a + 3200]; c = np.polyfit(tt[:len(seg)], seg, 1); ph[a:a + len(seg)] = np.polyval(c, tt[:len(seg)])
        g = T[(np.mod(ph + delta, 2 * np.pi) / (2 * np.pi) * GRIDN).astype(int) % GRIDN]
        lw = lev[lev.file_no == k].sort_values("win").level.to_numpy()
        win = np.minimum(np.arange(n) // 640, len(lw) - 1)
        gm = (np.bincount(win, g) / np.bincount(win))[win]
        on = lw > np.quantile(lw, GATE_Q)
        shape = np.where(on[win], g / gm, 1.0)
        out.append((lw[win] * shape * SCALE).astype(np.float32))
        print(name[:9], k, n, f"{time.time()-t0:.0f}s", flush=True)
pred = np.concatenate(out); print("total", len(pred), pred.min(), np.median(pred), pred.max())
assert len(pred) == 80171531
with open("/kaggle/working/submission.csv", "w") as fh:
    fh.write("ID,target\n")
    for s in range(0, len(pred), 5_000_000):
        np.savetxt(fh, np.column_stack([np.arange(s, min(s + 5_000_000, len(pred))), pred[s:s + 5_000_000]]), fmt=["%d", "%.4f"], delimiter=",")
os.system("cd /kaggle/working && zip -q submission.zip submission.csv && rm submission.csv && ls -la")
print("done", f"{time.time()-t0:.0f}s")
