"""Build the 1,372 derived features once and save them for every model (week 12).

python build_derived.py <prepared.parquet> <out.parquet>
Writes <out.parquet> (float32) and <out>.feats.txt (feature list, one per line).
Families: sensor stats, spectral, shape ratios, 3-phase aggregates, cross-sensor ratios,
temporal (1 s / 5 s rolling mean, 1 s rolling std, first diff — past windows only),
condition interactions (x ae, x ap, x ae*ap), wear interaction (x cum_pass), context.
"""
import sys, time
import numpy as np
import pandas as pd
import cnc_common as C


def build(df):
    df = df.sort_values(["cond", "file_idx", "t"]).reset_index(drop=True)
    BASE, SPECF = C.sensor_feats(df), C.extra_feats(df)
    F = {}
    for ch in sorted({c.rsplit("_", 1)[0] for c in BASE}):
        rms = df[f"{ch}_rms"] + 1e-9
        F[f"{ch}_std/rms"], F[f"{ch}_p2p/rms"], F[f"{ch}_mean/rms"] = df[f"{ch}_std"] / rms, df[f"{ch}_p2p"] / rms, df[f"{ch}_mean"] / rms
    for grp in ("Spindle_C", "X_Current", "Y_Current", "Z_Current"):
        ph = [f"{grp}_{p}" for p in "RST" if f"{grp}_{p}_rms" in df]
        for st in ("mean", "std", "rms", "p2p"):
            F[f"{grp}_3p_{st}"] = df[[f"{p}_{st}" for p in ph]].mean(1)
        r = df[[f"{p}_rms" for p in ph]]
        F[f"{grp}_imbalance"] = (r.max(1) - r.min(1)) / (r.mean(1) + 1e-9)
    F["SpC/XC"] = F["Spindle_C_3p_rms"] / (F["X_Current_3p_rms"] + 1e-9)
    F["SpC/YC"] = F["Spindle_C_3p_rms"] / (F["Y_Current_3p_rms"] + 1e-9)
    F["XC/YC"] = F["X_Current_3p_rms"] / (F["Y_Current_3p_rms"] + 1e-9)
    F["ZC/XC"] = F["Z_Current_3p_rms"] / (F["X_Current_3p_rms"] + 1e-9)
    F["ACC1/ACC2"] = df.ACC_1_rms / (df.ACC_2_rms + 1e-9)
    F["ACC*SpC"] = df.ACC_1_rms * F["Spindle_C_3p_rms"]
    F = pd.DataFrame(F, index=df.index)
    CORE = BASE + SPECF + list(F.columns)
    df = pd.concat([df, F], axis=1)

    D, g = {}, df.groupby("group")
    for c in BASE:
        s = g[c]
        D[f"{c}_r10"] = s.transform(lambda x: x.rolling(10, min_periods=1).mean())
        D[f"{c}_r50"] = s.transform(lambda x: x.rolling(50, min_periods=1).mean())
        D[f"{c}_sd10"] = s.transform(lambda x: x.rolling(10, min_periods=2).std()).fillna(0)
        D[f"{c}_d1"] = s.diff().fillna(0)
    D = pd.DataFrame(D, index=df.index)
    TEMP = list(D.columns)
    df = pd.concat([df, D], axis=1)

    I = {}
    for c in CORE + [f"{c}_r10" for c in BASE]:
        I[f"{c}*ae"], I[f"{c}*ap"], I[f"{c}*aeap"] = df[c] * df.ae, df[c] * df.ap, df[c] * df.ae * df.ap
    for c in BASE:
        I[f"{c}*pass"] = df[c] * df.cum_pass
    I = pd.DataFrame(I, index=df.index)
    df = pd.concat([df, I], axis=1)
    feats = list(dict.fromkeys(CORE + TEMP + list(I.columns) + C.COND_FEATS + C.CTX_FEATS))
    return df, feats


if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    t0 = time.time()
    df, feats = build(pd.read_parquet(src))
    keep = feats + [c for c in C.ALL_TARGETS + ["cond", "file_idx", "split", "is_last_train", "group", "file_no"] if c not in feats]
    out = df[keep]
    num = out.select_dtypes("number").columns
    out = out.astype({c: np.float32 for c in num if out[c].dtype == np.float64})
    out.to_parquet(dst, compression="zstd")
    open(dst + ".feats.txt", "w", encoding="utf-8").write("\n".join(feats))
    print(f"{out.shape}, {len(feats)} features, {time.time()-t0:.0f}s")
