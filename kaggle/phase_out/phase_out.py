"""Export raw ACC_1 rotation phase (58-75 Hz Hilbert, linear fit per 3200 samples) for every test sample,
in submission order, as uint8 (256 steps per revolution). No model, no labels."""
import glob, os, time
import numpy as np, pyarrow.parquet as pq
from scipy.signal import butter, sosfiltfilt, hilbert
t0 = time.time(); FS = 6400
sos = butter(4, [58, 75], btype="band", fs=FS, output="sos")
out, rows = [], []
for path in sorted(glob.glob("/kaggle/input/**/Sensors_test/*.parquet", recursive=True)):
    name = os.path.basename(path).replace(".parquet", "")
    t = pq.read_table(path, columns=["file_no", "ACC_1"]); fno = t.column("file_no").to_numpy(); acc = t.column("ACC_1").to_numpy().astype(np.float64)
    starts = np.r_[0, np.where(np.diff(fno) != 0)[0] + 1, len(fno)]
    for s, e in zip(starts[:-1], starts[1:]):
        n = e - s; u = np.unwrap(np.angle(hilbert(sosfiltfilt(sos, acc[s:e]))))
        ph = np.empty(n); tt = np.arange(3200)
        for a in range(0, n, 3200):
            seg = u[a:a + 3200]; c = np.polyfit(tt[:len(seg)], seg, 1); ph[a:a + len(seg)] = np.polyval(c, tt[:len(seg)])
        out.append((np.mod(ph, 2 * np.pi) / (2 * np.pi) * 256).astype(np.int64).clip(0, 255).astype(np.uint8))
        rows.append(f"{name},{fno[s]},{n}"); print(name[:9], fno[s], n, f"{time.time()-t0:.0f}s", flush=True)
ph = np.concatenate(out); assert len(ph) == 80171531, len(ph)
np.save("/kaggle/working/test_phase_u8.npy", ph)
open("/kaggle/working/phase_counts.csv", "w").write("src,file_no,n\n" + "\n".join(rows) + "\n")
print("done", f"{time.time()-t0:.0f}s")
