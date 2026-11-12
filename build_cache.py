"""Build 0.1 s window feature caches for the *_merged.parquet files.

python build_cache.py <parquet> [<parquet> ...] [--out cache] [--max-batches N]

Same features as week10_CNC_cutting_force.ipynb (cell "window_table/extract"), so the
notebooks pick the output up as-is: <out>/<name>_win640.parquet and <out>/<name>_raw.parquet.
Adds Fres_rms (RMS of the resultant force) as an extra target candidate.
"""
import os, sys, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FS = 6400
WIN_SEC = 0.1
WIN = int(FS * WIN_SEC)
TARGETS = ["Fx", "Fy", "Fz"]
META = ["file", "file_no", "time_s"]


def window_table(seg, t0, file_no, cols, sensors):
    n = len(seg) // WIN
    a = seg[: n * WIN].reshape(n, WIN, len(cols)).astype(np.float64)
    out = {"file_no": np.full(n, file_no), "t": t0 + np.arange(n) * WIN_SEC}
    idx = {c: i for i, c in enumerate(cols)}
    for c in sensors:
        x = a[:, :, idx[c]]
        out[f"{c}_mean"] = x.mean(1)
        out[f"{c}_std"] = x.std(1)
        out[f"{c}_rms"] = np.sqrt((x ** 2).mean(1))
        out[f"{c}_p2p"] = x.max(1) - x.min(1)
    F = a[:, :, [idx[c] for c in TARGETS]]
    for j, c in enumerate(TARGETS):
        out[f"{c}_mean"] = F[:, :, j].mean(1)
        out[f"{c}_rms"] = np.sqrt((F[:, :, j] ** 2).mean(1))
    res = np.sqrt((F ** 2).sum(2))
    out["Fres_mean"] = res.mean(1)
    out["Fres_std"] = res.std(1)
    out["Fres_rms"] = np.sqrt((res ** 2).mean(1))
    if SPEC:
        out.update(spec_features(a, idx, sensors))
    return pd.DataFrame(out)


# --- frequency / shape features (--spec) ---------------------------------------------
SPEC = False
TOOTH_HZ = 4000 / 60 * 2              # 2-flute tool at 4000 rpm → 133.3 Hz
BANDS = [(0, 100), (100, 300), (300, 800), (800, 1600), (1600, 3200)]
SPEC_CH = ["ACC_1", "ACC_2", "SOUND1", "Spindle_C_R", "X_Current_R", "Y_Current_R", "Z_Current_R"]


def spec_features(a, idx, sensors):
    freqs = np.fft.rfftfreq(WIN, 1 / FS)                       # 10 Hz resolution
    hann = np.hanning(WIN)
    out = {}
    for c in [c for c in SPEC_CH if c in sensors]:
        x = a[:, :, idx[c]]
        x = x - x.mean(1, keepdims=True)
        P = np.abs(np.fft.rfft(x * hann, axis=1)) ** 2          # power spectrum per window
        tot = P.sum(1) + 1e-12
        for k in range(1, 5):                                     # tooth-passing harmonics 1x..4x
            f0 = k * TOOTH_HZ
            out[f"{c}_tp{k}"] = np.log1p(P[:, (freqs > f0 - 15) & (freqs < f0 + 15)].sum(1))
        for lo, hi in BANDS:
            out[f"{c}_b{lo}_{hi}"] = np.log1p(P[:, (freqs >= lo) & (freqs < hi)].sum(1))
        out[f"{c}_centroid"] = (P * freqs).sum(1) / tot
        sd = x.std(1) + 1e-12
        out[f"{c}_kurt"] = ((x / sd[:, None]) ** 4).mean(1)
        out[f"{c}_skew"] = ((x / sd[:, None]) ** 3).mean(1)
        out[f"{c}_crest"] = np.abs(x).max(1) / sd
    return out


def extract(path, raw_sec=90, batch=2_000_000, max_batches=None):
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    sensors = [c for c in names if c not in META + TARGETS]
    cols = sensors + TARGETS
    key = "file_no" if "file_no" in names else "file"
    extra = ["file"] if "file" in names and key != "file" else []
    buf, tbuf, parts, raw, fname = {}, {}, [], [], {}
    first_file = None
    for bi, b in enumerate(pf.iter_batches(batch_size=batch, columns=[key, "time_s"] + extra + cols)):
        if max_batches and bi >= max_batches:
            break
        fno = b.column(key).to_pandas().to_numpy()
        ts = b.column("time_s").to_numpy()
        data = np.column_stack([b.column(c).to_numpy(zero_copy_only=False) for c in cols]).astype(np.float32)
        for k in pd.unique(fno):
            m = fno == k
            seg, tseg = data[m], ts[m]
            if k not in fname:
                fname[k] = str(b.column("file" if "file" in names else key)[int(np.argmax(m))].as_py())
            if first_file is None:
                first_file = k
            if k == first_file and sum(len(r) for r in raw) < raw_sec * FS:
                raw.append(pd.DataFrame(seg, columns=cols).assign(time_s=tseg))
            if k in buf:
                seg = np.vstack([buf.pop(k), seg]); tseg = np.concatenate([tbuf.pop(k), tseg])
            n = len(seg) // WIN
            if n:
                parts.append(window_table(seg[: n * WIN], tseg[0], k, cols, sensors))
            buf[k], tbuf[k] = seg[n * WIN:], tseg[n * WIN:]
    df = pd.concat(parts, ignore_index=True)
    df["mat_file"] = df["file_no"].map(fname)
    df["cum_pass"] = df["mat_file"].str.extract(r"(\d+)p(?:\.mat)?$")[0].astype(float)
    raw = pd.concat(raw, ignore_index=True).iloc[: raw_sec * FS]
    return df, raw


if __name__ == "__main__":
    args = sys.argv[1:]
    out = args[args.index("--out") + 1] if "--out" in args else "cache"
    mb = int(args[args.index("--max-batches") + 1]) if "--max-batches" in args else None
    paths = [a for a in args if a.endswith(".parquet")]
    SPEC = "--spec" in args
    os.makedirs(out, exist_ok=True)
    for p in paths:
        name = os.path.basename(p).replace(".parquet", "")
        fc, rc = f"{out}/{name}_win{WIN}{'_spec' if SPEC else ''}.parquet", f"{out}/{name}_raw.parquet"
        if os.path.exists(fc) and not mb:
            print("skip (exists):", fc, flush=True); continue
        t0 = time.time()
        d, raw = extract(p, max_batches=mb)
        d.to_parquet(fc + ".tmp"); raw.to_parquet(rc)
        os.replace(fc + ".tmp", fc)
        print(f"{name}: {len(d):,} windows, {d.file_no.nunique()} files, {time.time() - t0:.0f}s", flush=True)
