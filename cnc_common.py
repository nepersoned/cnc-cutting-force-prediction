"""Shared data prep for the week-12 experiments (4 final datasets).

load(spec=False) → DataFrame of cutting windows with cond/ae/ap/cum_pass/file_idx/split columns.
Split (main): per condition, first 70% of files (by cumulative pass) = train, rest = test.
Truncated files (< 50% of the condition's median length) are dropped (exp08 243p).
"""
import glob, os, re
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
TARGETS = ["Fx_rms", "Fy_rms", "Fz_rms"]
ALL_TARGETS = TARGETS + ["Fres_rms"]
FORCE_PREFIX = ("Fx", "Fy", "Fz", "Fres", "Spindle_V")
COND_FEATS = ["ae", "ap"]
CTX_FEATS = ["cum_pass", "t"]
TRAIN_FRAC = 0.7


def _cond(path):
    m = re.search(r"(exp\d+)_S(\d+)_F(\d+)_ae(\d+)u_ap(\d+)u", os.path.basename(path))
    return dict(cond=m.group(1), ae=int(m.group(4)) / 1000, ap=int(m.group(5)) / 1000)


def load(spec=False):
    pat = f"{CACHE}/4000_exp*_win640{'_spec' if spec else ''}.parquet"
    frames = []
    for f in sorted(glob.glob(pat)):
        d = pd.read_parquet(f)
        c = _cond(f)
        d = d.assign(**c)
        # cutting detection per condition (force level differs between conditions)
        km = KMeans(2, n_init=10, random_state=0).fit(np.log1p(d[["Fres_std"]]))
        lab = km.labels_ == np.argmax(km.cluster_centers_.ravel())
        d["cutting"] = (pd.Series(lab.astype(float)).groupby(d.file_no.to_numpy())
                        .transform(lambda s: s.rolling(5, center=True, min_periods=1).mean()) > 0.5).to_numpy()
        n = d.groupby("file_no").size()
        d = d[d.file_no.isin(n[n >= 0.5 * n.median()].index)]          # drop truncated files
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df = df[df.cutting].reset_index(drop=True)
    df["file_idx"] = df.groupby("cond").cum_pass.rank(method="dense").astype(int)
    n_files = df.groupby("cond").file_idx.transform("max")
    n_tr = np.ceil(n_files * TRAIN_FRAC)
    df["split"] = np.where(df.file_idx <= n_tr, "train", "test")
    df["is_last_train"] = df.file_idx == n_tr                           # CV_last validation file
    df["group"] = df.cond + "#" + df.file_idx.astype(str)
    return df


def sensor_feats(df):
    return [c for c in df.columns
            if any(c.endswith(s) for s in ("_mean", "_std", "_rms", "_p2p")) and not c.startswith(FORCE_PREFIX)]


def extra_feats(df):
    base = set(sensor_feats(df))
    return [c for c in df.columns if c.split("_")[0] not in ("Fx", "Fy", "Fz", "Fres") and not c.startswith("Spindle_V")
            and c not in base and any(c.endswith(s) for s in ("_centroid", "_kurt", "_skew", "_crest"))
            or re.search(r"_(tp\d|b\d+_\d+)$", c) and not c.startswith(FORCE_PREFIX)]


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    rmse = mean_squared_error(y, p) ** 0.5
    return dict(RMSE=rmse, MAE=mean_absolute_error(y, p), R2=r2_score(y, p), NRMSE=rmse / np.std(y), bias=np.mean(p - y))


def report(te, preds, model):
    """preds: {target: array aligned to te}. Returns rows overall + per condition."""
    rows = []
    for y, p in preds.items():
        rows.append(dict(model=model, target=y, cond="ALL", **metrics(te[y], p)))
        for c, idx in te.groupby("cond").indices.items():
            rows.append(dict(model=model, target=y, cond=c, **metrics(te[y].to_numpy()[idx], np.asarray(p)[idx])))
    return rows


if __name__ == "__main__":
    df = load()
    print(df.shape)
    print(df.groupby(["cond", "split"]).cum_pass.agg(["min", "max", "nunique", "size"]))
    print(len(sensor_feats(df)), "sensor feats")
