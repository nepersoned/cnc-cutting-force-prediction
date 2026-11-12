"""Feature engineering experiments with Ridge (week 12): selection / transformation / frequency.

python exp_features.py
Every variant is scored on CV_last (last training file of each condition) and on the test files.
Results → results/features.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import cnc_common as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
df = C.load(spec=True).sort_values(["cond", "file_idx", "t"]).reset_index(drop=True)
BASE = C.sensor_feats(df)
SPECF = C.extra_feats(df)
CTX = C.COND_FEATS + C.CTX_FEATS
Y = C.ALL_TARGETS
fam = lambda c: c.split("_")[0] if c.startswith(("ACC", "SOUND")) else "_".join(c.split("_")[:2])

# --- derived columns -----------------------------------------------------------------
for c in BASE:                                           # condition interactions
    df[f"{c}*ae"] = df[c] * df.ae
    df[f"{c}*ap"] = df[c] * df.ap
INTER = [f"{c}*{k}" for c in BASE for k in ("ae", "ap")]
for c in BASE:                                             # signed log
    df[f"log_{c}"] = np.sign(df[c]) * np.log1p(np.abs(df[c]))
LOGF = [f"log_{c}" for c in BASE]
df["log_ae"], df["log_ap"] = np.log(df.ae), np.log(df.ap)
for c in BASE:                                             # 1 s rolling mean (lag smoothing)
    df[f"{c}_r10"] = df.groupby("group")[c].transform(lambda s: s.rolling(10, min_periods=1).mean())
ROLL = [f"{c}_r10" for c in BASE]

tr_m = (df.split == "train").to_numpy(); te_m = ~tr_m
fit_m = tr_m & ~df.is_last_train.to_numpy(); val_m = df.is_last_train.to_numpy()
ALPHAS = np.logspace(-3, 3, 13)


def ridge(feats, y, log_y=False, per_cond=False):
    """returns (val_pred on val_m rows, test_pred on te_m rows), alpha picked on CV_last"""
    def fitpred(mfit, mpred, a):
        out = np.zeros(mpred.sum())
        groups = df.cond.unique() if per_cond else [None]
        for g in groups:
            mf = mfit & ((df.cond == g).to_numpy() if g else True)
            mp = mpred & ((df.cond == g).to_numpy() if g else True)
            if mp.sum() == 0: continue
            yy = np.log(df.loc[mf, y]) if log_y else df.loc[mf, y]
            p = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(df.loc[mf, feats], yy).predict(df.loc[mp, feats])
            out[np.searchsorted(np.where(mpred)[0], np.where(mp)[0])] = np.exp(p) if log_y else p
        return out
    a = min(ALPHAS, key=lambda a: C.metrics(df.loc[val_m, y], fitpred(fit_m, val_m, a))["RMSE"])
    return fitpred(fit_m, val_m, a), fitpred(tr_m, te_m, a)


DROP = lambda fams: [c for c in BASE if fam(c) not in fams]
VARIANTS = {
    "0 기준: 센서 통계": dict(feats=BASE + CTX),
    # selection
    "S1 음향 제외": dict(feats=DROP({"SOUND1"}) + CTX),
    "S2 음향·Y축 전류 제외": dict(feats=DROP({"SOUND1", "Y_Current"}) + CTX),
    "S3 전류만": dict(feats=[c for c in BASE if "Current" in c or c.startswith("Spindle_C")] + CTX),
    "S4 가속도 제외": dict(feats=DROP({"ACC"}) + CTX),
    "S5 3상 평균만 (R/S/T 합치기)": dict(feats="phase"),
    # transformation
    "T1 조건 상호작용 (×ae, ×ap)": dict(feats=BASE + INTER + CTX),
    "T2 log 변환 (feature + 타깃)": dict(feats=LOGF + ["log_ae", "log_ap"] + C.CTX_FEATS, log_y=True),
    "T3 1초 이동평균 추가": dict(feats=BASE + ROLL + CTX),
    "T4 조건별 모델": dict(feats=BASE + C.CTX_FEATS, per_cond=True),
    # frequency
    "F1 주파수 feature 추가": dict(feats=BASE + SPECF + CTX),
    "F2 주파수 + 조건 상호작용": dict(feats=BASE + SPECF + INTER + CTX),
    "F3 주파수 + log": dict(feats=LOGF + SPECF + ["log_ae", "log_ap"] + C.CTX_FEATS, log_y=True),
}

# 3-phase averaging (R/S/T → one column per stat)
PH = []
for c in BASE:
    if c.split("_")[2] in ("R", "S", "T") if c.count("_") >= 3 else False:
        k = c.replace(f"_{c.split('_')[2]}_", "_3p_")
        if k not in df: df[k] = df[[c.replace(f"_{c.split('_')[2]}_", f"_{p}_") for p in "RST"]].mean(1)
        if k not in PH: PH.append(k)
    elif c not in PH: PH.append(c)
VARIANTS["S5 3상 평균만 (R/S/T 합치기)"]["feats"] = PH + CTX

rows = []
for name, kw in VARIANTS.items():
    for y in Y:
        pv, pt = ridge(kw["feats"], y, kw.get("log_y", False), kw.get("per_cond", False))
        mv, mt = C.metrics(df.loc[val_m, y], pv), C.metrics(df.loc[te_m, y], pt)
        rows.append(dict(variant=name, target=y, n_feat=len(kw["feats"]), CV_last=mv["RMSE"], test_RMSE=mt["RMSE"], test_R2=mt["R2"], test_bias=mt["bias"]))
        print(f"{name:28s} {y:9s} CV_last {mv['RMSE']:7.2f}  test {mt['RMSE']:7.2f}  R2 {mt['R2']:.3f}", flush=True)
r = pd.DataFrame(rows); r.to_csv(f"{OUT}/features.csv", index=False)
print(r.pivot_table(index="variant", columns="target", values="test_RMSE").round(2))
print(r.pivot_table(index="variant", columns="target", values="CV_last").round(2))
