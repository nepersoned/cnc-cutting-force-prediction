import glob, os, pyarrow.parquet as pq, pandas as pd
R = "/kaggle/input"
for root, dirs, files in os.walk(R):
    for f in files: print(os.path.join(root, f), os.path.getsize(os.path.join(root, f)))
sub = glob.glob(f"{R}/**/sampleSubmission.csv", recursive=True)[0]
s = pd.read_csv(sub, nrows=20); print("\n== sampleSubmission head"); print(s)
it = pd.read_csv(sub, chunksize=2_000_000); n = 0; ids = []
for ch in it:
    n += len(ch); ids.append(ch.iloc[[0, -1], 0].tolist())
print("rows", n, "first/last ids per chunk", ids[:3], ids[-2:])
for f in sorted(glob.glob(f"{R}/**/*.parquet", recursive=True)):
    pf = pq.ParquetFile(f); m = pf.metadata
    print("\n==", f.split("/open/")[-1], "rows", m.num_rows, "rg", m.num_row_groups)
    print(" schema:", [(c.name, str(c.physical_type)) for c in pf.schema][:40])
    t = pf.read_row_group(0).to_pandas()
    print(t.head(3).to_string()); print(t.iloc[:, :6].describe().T.to_string()[:1500])
    if "file" in t.columns: print(" file values (rg0):", t["file"].unique()[:10])
