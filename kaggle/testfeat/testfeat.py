"""Window (640 samples = 0.1 s) features for the Kaggle test files, same definition as the local cache."""
import glob, os, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
WIN = 640
META = ["file", "file_no", "time_s"]
out_rows, counts = [], []
for path in sorted(glob.glob("/kaggle/input/**/Sensors_test/*.parquet", recursive=True)):
    t0 = time.time(); name = os.path.basename(path).replace(".parquet", "")
    pf = pq.ParquetFile(path); names = pf.schema_arrow.names
    sensors = [c for c in names if c not in META and not c.startswith("Spindle_V")]
    buf, parts, nrow, order = {}, [], {}, []
    for b in pf.iter_batches(batch_size=2_000_000, columns=["file_no"] + sensors):
        fno = b.column("file_no").to_numpy()
        data = np.column_stack([b.column(c).to_numpy(zero_copy_only=False) for c in sensors]).astype(np.float32)
        for k in pd.unique(fno):
            seg = data[fno == k]
            if k not in nrow: nrow[k] = 0; order.append(int(k))
            nrow[k] += len(seg)
            if k in buf: seg = np.vstack([buf.pop(k), seg])
            n = len(seg) // WIN
            if n:
                a = seg[: n * WIN].reshape(n, WIN, len(sensors)).astype(np.float64)
                d = {"file_no": np.full(n, k)}
                for j, c in enumerate(sensors):
                    x = a[:, :, j]
                    d[f"{c}_mean"], d[f"{c}_std"] = x.mean(1), x.std(1)
                    d[f"{c}_rms"], d[f"{c}_p2p"] = np.sqrt((x ** 2).mean(1)), x.max(1) - x.min(1)
                parts.append(pd.DataFrame(d))
            buf[k] = seg[n * WIN:]
    df = pd.concat(parts, ignore_index=True)
    df["win"] = df.groupby("file_no").cumcount()
    df["src"] = name
    out_rows.append(df)
    for k in order: counts.append(dict(src=name, file_no=k, n_samples=nrow[k], n_windows=int((df.file_no == k).sum())))
    print(name, df.shape, f"{time.time()-t0:.0f}s", flush=True)
pd.concat(out_rows, ignore_index=True).to_parquet("/kaggle/working/test_win640.parquet")
pd.DataFrame(counts).to_csv("/kaggle/working/test_counts.csv", index=False)
print(pd.DataFrame(counts))
