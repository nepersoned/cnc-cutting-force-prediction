"""Builds week12_CNC_final_modeling.ipynb (no outputs). Run it with nbclient to get the executed version."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 12주차: 확장 데이터셋 모델링 · 후보 모델 · AutoML 비교 · Feature Engineering

**빅데이터 모델링 10팀** (배진형, 한지원, 서윤국) · CNC 밀링 절삭력 예측

| 항목 | 내용 |
|---|---|
| 데이터 | 교수님 최종 데이터 4개 조건 (ae ∈ {5, 7} mm × ap ∈ {1, 3} mm, S4000 F400), 약 2억 행 · 17.6 GB |
| 타깃 | **`Fres_rms`** = 0.1초 윈도우 합력 RMS = √(Fx_rms² + Fy_rms² + Fz_rms²) (절삭 구간만) |
| 평가 | 조건별 앞 70% 파일 학습 → 뒤 30% 테스트(공구 마모가 더 진행된 구간), **RMSE [N]** |
| 최종 모델 | **H2 하이브리드**: 축별 log-Ridge(I) + 축별 Ridge+LightGBM 잔차(D), Z축 전류 3상 크기·CV_last로 고른 센서, 사전 설정 외삽 게이트 |

**목차**
1. 확장된 데이터셋 (4개 조건) 구성과 EDA
2. 평가 설계
3. 후보 모델 실험 (Ridge · Linear SVR · TCN · LightGBM 잔차)
4. vs. AutoML (FLAML · AutoGluon)
5. Feature Engineering (선택 · 변환 · 주파수 · 축별 분해 · SHAP)
6. 최종 모델과 결과 요약
""")

md(r"""
## 0. 환경 설정

- **Colab**: 아래 설치 셀을 실행한 뒤, Google Drive에 데이터를 올려 둡니다. 원본 `4000_exp*_merged.parquet`(17.6 GB) 대신 **특징 캐시 `cache/*_win640_spec.parquet`(약 540 MB)** 를 올리면 원본 없이 바로 실행됩니다.
- 이 노트북은 로컬에서 끝까지 실행한 결과(출력·그래프)를 포함하고 있습니다.
""")
code(r"""
# Colab 전용 패키지 설치 (로컬에서는 건너뜀)
try:
    import google.colab  # noqa
    !pip -q install lightgbm shap "flaml[automl]" "autogluon.tabular[lightgbm,catboost]"
except ImportError:
    pass
""")
code(r"""
import os, re, glob, time, warnings
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR
import lightgbm as lgb
warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 200)
plt.rcParams["figure.dpi"] = 110
for f in ["Malgun Gothic", "NanumGothic", "AppleGothic"]:
    if any(f in x.name for x in __import__("matplotlib").font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f; break
plt.rcParams["axes.unicode_minus"] = False
SEED = 0; np.random.seed(SEED)
T0 = time.time()
""")
code(r"""
try:
    import google.colab
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = "/content/drive/MyDrive"
    CACHE = next(iter(sorted({os.path.dirname(p) for p in glob.glob(f"{ROOT}/**/*_win640_spec.parquet", recursive=True)})), f"{ROOT}/cache")
    RAW = sorted(p for p in glob.glob(f"{ROOT}/**/4000_exp*_merged.parquet", recursive=True) if "/cache/" not in p)
except ImportError:
    CACHE = os.environ.get("CACHE_DIR", "./cache")
    RAW = sorted(glob.glob(os.environ.get("DATA_GLOB", "./4000_exp*_merged.parquet")))
os.makedirs(CACHE, exist_ok=True)
print("cache:", CACHE, "| raw files:", len(RAW))
""")

md(r"""
## 1. 확장된 데이터셋 (4개 조건)

### 1-1. 0.1초 윈도우 특징 캐시
원본은 6,400 Hz 신호 약 2억 행입니다. 파일을 스트리밍으로 읽어 0.1초(640 샘플) 윈도우마다 특징을 계산합니다.
- 센서 15개(스핀들 전압 제외) × mean / std / rms / p2p
- 주파수·파형 특징 7개 채널 × 13개: 날 통과 주파수(2날 × 4000 rpm = 133 Hz) 1–4배 성분, 대역 에너지 5개, 스펙트럼 무게중심, 첨도, 왜도, 파고율
- 타깃: Fx/Fy/Fz RMS와 합력 RMS. 캐시가 있으면 건너뜁니다.
""")
code(r"""
FS, WIN = 6400, 640
TARGETS = ["Fx", "Fy", "Fz"]
META = ["file", "file_no", "time_s"]
TOOTH_HZ = 4000 / 60 * 2
BANDS = [(0, 100), (100, 300), (300, 800), (800, 1600), (1600, 3200)]
SPEC_CH = ["ACC_1", "ACC_2", "SOUND1", "Spindle_C_R", "X_Current_R", "Y_Current_R", "Z_Current_R"]
FREQS = np.fft.rfftfreq(WIN, 1 / FS); HANN = np.hanning(WIN)


def window_table(seg, t0, file_no, cols, sensors):
    n = len(seg) // WIN
    a = seg[: n * WIN].reshape(n, WIN, len(cols)).astype(np.float64)
    idx = {c: i for i, c in enumerate(cols)}
    out = {"file_no": np.full(n, file_no), "t": t0 + np.arange(n) * 0.1}
    for c in sensors:
        x = a[:, :, idx[c]]
        out[f"{c}_mean"], out[f"{c}_std"] = x.mean(1), x.std(1)
        out[f"{c}_rms"], out[f"{c}_p2p"] = np.sqrt((x ** 2).mean(1)), x.max(1) - x.min(1)
    F = a[:, :, [idx[c] for c in TARGETS]]
    for j, c in enumerate(TARGETS):
        out[f"{c}_mean"], out[f"{c}_rms"] = F[:, :, j].mean(1), np.sqrt((F[:, :, j] ** 2).mean(1))
    res = np.sqrt((F ** 2).sum(2))
    out["Fres_mean"], out["Fres_std"], out["Fres_rms"] = res.mean(1), res.std(1), np.sqrt((res ** 2).mean(1))
    for c in [c for c in SPEC_CH if c in sensors]:
        x = a[:, :, idx[c]]; x = x - x.mean(1, keepdims=True)
        P = np.abs(np.fft.rfft(x * HANN, axis=1)) ** 2
        for k in range(1, 5):
            f0 = k * TOOTH_HZ; out[f"{c}_tp{k}"] = np.log1p(P[:, (FREQS > f0 - 15) & (FREQS < f0 + 15)].sum(1))
        for lo, hi in BANDS:
            out[f"{c}_b{lo}_{hi}"] = np.log1p(P[:, (FREQS >= lo) & (FREQS < hi)].sum(1))
        out[f"{c}_centroid"] = (P * FREQS).sum(1) / (P.sum(1) + 1e-12)
        sd = x.std(1) + 1e-12
        out[f"{c}_kurt"], out[f"{c}_skew"] = ((x / sd[:, None]) ** 4).mean(1), ((x / sd[:, None]) ** 3).mean(1)
        out[f"{c}_crest"] = np.abs(x).max(1) / sd
    return pd.DataFrame(out)


def extract(path, batch=2_000_000):
    pf = pq.ParquetFile(path); names = pf.schema_arrow.names
    sensors = [c for c in names if c not in META + TARGETS]; cols = sensors + TARGETS
    buf, tbuf, parts, fname = {}, {}, [], {}
    for b in pf.iter_batches(batch_size=batch, columns=["file_no", "time_s", "file"] + cols):
        fno, ts = b.column("file_no").to_numpy(), b.column("time_s").to_numpy()
        data = np.column_stack([b.column(c).to_numpy(zero_copy_only=False) for c in cols]).astype(np.float32)
        for k in pd.unique(fno):
            m = fno == k; seg, tseg = data[m], ts[m]
            fname.setdefault(k, str(b.column("file")[int(np.argmax(m))].as_py()))
            if k in buf: seg, tseg = np.vstack([buf.pop(k), seg]), np.concatenate([tbuf.pop(k), tseg])
            n = len(seg) // WIN
            if n: parts.append(window_table(seg[: n * WIN], tseg[0], k, cols, sensors))
            buf[k], tbuf[k] = seg[n * WIN:], tseg[n * WIN:]
    df = pd.concat(parts, ignore_index=True)
    df["mat_file"] = df.file_no.map(fname)
    df["cum_pass"] = df.mat_file.str.extract(r"(\d+)p(?:\.mat)?$")[0].astype(float)
    return df


for p in RAW:
    out = f"{CACHE}/{os.path.basename(p).replace('.parquet', '')}_win640_spec.parquet"
    if not os.path.exists(out):
        t = time.time(); extract(p).to_parquet(out); print(f"built {os.path.basename(out)} {time.time()-t:.0f}s")
CACHES = sorted(glob.glob(f"{CACHE}/4000_exp*_win640_spec.parquet"))
print(len(CACHES), "cache files:", [os.path.basename(c)[:9] for c in CACHES])
""")

md(r"""
### 1-2. 절삭 구간 검출과 학습/테스트 분할
- 절삭 여부: 조건마다 합력 표준편차(log)에 KMeans(2개 군집) → 0.5초 다수결로 짧은 끊김 제거 (조건마다 힘 크기가 달라 조건별로 검출)
- 잘린 파일(그 조건 파일 길이 중앙값의 50% 미만, exp08 243p)은 제외
- **분할**: 조건마다 앞 70% 파일 학습 / 뒤 30% 테스트. 테스트는 학습 때보다 공구가 더 마모된 구간이라 **외삽** 문제입니다.
""")
code(r"""
frames = []
for f in CACHES:
    m = re.search(r"(exp\d+)_S\d+_F\d+_ae(\d+)u_ap(\d+)u", os.path.basename(f))
    d = pd.read_parquet(f).assign(cond=m.group(1), ae=int(m.group(2)) / 1000, ap=int(m.group(3)) / 1000)
    km = KMeans(2, n_init=10, random_state=0).fit(np.log1p(d[["Fres_std"]]))
    lab = (km.labels_ == np.argmax(km.cluster_centers_.ravel())).astype(float)
    d["cutting"] = (pd.Series(lab).groupby(d.file_no.to_numpy()).transform(lambda s: s.rolling(5, center=True, min_periods=1).mean()) > 0.5).to_numpy()
    n = d.groupby("file_no").size()
    d["truncated"] = d.file_no.isin(n[n < 0.5 * n.median()].index)
    frames.append(d)
raw = pd.concat(frames, ignore_index=True)
df = raw[raw.cutting & ~raw.truncated].copy()
df["file_idx"] = df.groupby("cond").cum_pass.rank(method="dense").astype(int)
n_tr = np.ceil(df.groupby("cond").file_idx.transform("max") * 0.7)
df["split"] = np.where(df.file_idx <= n_tr, "train", "test")
df["is_last_train"] = df.file_idx == n_tr                        # CV_last 검증 파일
df["group"] = df.cond + "#" + df.file_idx.astype(str)
df = df.sort_values(["cond", "file_idx", "t"]).reset_index(drop=True)
for c in df.select_dtypes("float64").columns: df[c] = df[c].astype(np.float32)

summary = df.groupby(["cond", "ae", "ap"]).apply(lambda g: pd.Series({
    "파일 수": g.file_idx.nunique(), "학습 Pass": f"{int(g[g.split=='train'].cum_pass.min())}–{int(g[g.split=='train'].cum_pass.max())}",
    "테스트 Pass": f"{int(g[g.split=='test'].cum_pass.min())}–{int(g[g.split=='test'].cum_pass.max())}",
    "절삭 윈도우": len(g), "Fres_rms 평균 [N]": round(g.Fres_rms.mean(), 1)})).reset_index()
print(f"전체 윈도우 {len(raw):,} → 절삭 구간 {len(df):,} (절삭 비율 {raw.cutting.mean():.1%}), 제외한 잘린 파일: "
      f"{raw[raw.truncated].groupby('cond').cum_pass.first().to_dict()}")
summary
""")

md(r"""
### 1-3. EDA: 공구 사용량에 따른 절삭력
""")
code(r"""
COND_COLOR = {"exp06": "tab:blue", "exp08": "tab:red", "exp12": "tab:green", "exp14": "tab:purple"}
LABEL = {c: f"{c} (ae{int(g.ae.iloc[0])}, ap{int(g.ap.iloc[0])})" for c, g in df.groupby("cond")}
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
for c, g in df.groupby("cond"):
    med = g.groupby("cum_pass").agg(F=("Fres_rms", "median"), s=("split", "first"))
    ax[0].plot(med.index, med.F, "-o", ms=3, color=COND_COLOR[c], label=LABEL[c])
    te = med[med.s == "test"]; ax[0].plot(te.index, te.F, "o", ms=7, mfc="none", color=COND_COLOR[c])
ax[0].set(xlabel="누적 Pass (공구 사용량)", ylabel="Fres_rms 중앙값 [N]", title="조건별 합력 RMS (빈 원 = 테스트 파일)"); ax[0].legend(fontsize=8)
g = df[df.cond == "exp08"].groupby("cum_pass")[["Fx_rms", "Fy_rms", "Fz_rms"]].median()
g.plot(ax=ax[1], marker="o", ms=3); ax[1].axvline(216, ls="--", c="gray"); ax[1].text(218, g.values.max() * 0.95, "216p 파일 없음\n→ 243p부터 Fz 급변", fontsize=8)
ax[1].set(xlabel="누적 Pass", ylabel="축별 RMS 중앙값 [N]", title="exp08 축별 절삭력")
plt.tight_layout(); plt.show()

s = df[df.cond == "exp08"].groupby("cum_pass")[["Spindle_C_R_rms", "ACC_1_rms", "Z_Current_R_rms"]].median()
print("exp08 189p → 270p: Fz 중앙값", round(g.Fz_rms.loc[189], 1), "→", round(g.Fz_rms.loc[270], 1), "N,  센서 변화율:",
      ((s.loc[270] / s.loc[189] - 1) * 100).round(1).to_dict(), "%")
""")
md(r"""
- 네 조건 모두 **초기에는 절삭력이 거의 일정하다가 마모가 진행되면 커집니다.** 테스트 파일(빈 원)은 대부분 이 증가 구간에 있어 학습 범위 밖을 예측해야 합니다.
- 조건마다 힘의 크기가 2–3배 다릅니다(ae·ap가 클수록 큼) → 조건 변수와 센서의 **상호작용**이 필요합니다.
- **exp08**은 216p 파일이 없고 243p부터 **Fz만 두 배 가까이 급변**합니다. 같은 구간에서 센서 변화는 몇 % 수준이라 센서만으로는 설명이 어렵습니다(공구 손상 추정). 그래서 결과를 항상 **전체**와 **exp08 제외(정상 조건)** 두 기준으로 봅니다.
""")

md(r"""
## 2. 평가 설계

| 항목 | 설정 |
|---|---|
| 지표 | RMSE [N] (보조 R²). `전체` = 4개 조건, `exp08 제외` = 정상 3개 조건 |
| 선택 기준 **CV_last** | 각 조건의 **마지막 학습 파일**을 검증으로 사용. 하이퍼파라미터·가중치는 이것으로만 고르고 테스트는 보지 않음 |
| 입력에서 제외 | Fx/Fy/Fz와 합력(정답), 스핀들 전압(힘과 같은 시점의 측정값) |
| 기본 변수 64개 | 센서 15개 × 4통계 + ae, ap, 누적 Pass, 파일 내 시간 |
""")
code(r"""
Y = "Fres_rms"; AXES = ["Fx_rms", "Fy_rms", "Fz_rms"]
tr = (df.split == "train").to_numpy(); te = ~tr
fit = tr & ~df.is_last_train.to_numpy(); val = df.is_last_train.to_numpy()
no8 = (df.cond != "exp08").to_numpy()
GRP = df.group.to_numpy()
CONDS = sorted(df.cond.unique())
y_res = df[Y].to_numpy(np.float64)
SENS = [c for c in df.columns if c.endswith(("_mean", "_std", "_rms", "_p2p")) and not c.startswith(("Fx", "Fy", "Fz", "Fres", "Spindle_V"))]
SPEC = [c for c in df.columns if re.search(r"_(tp\d|b\d+_\d+|centroid|kurt|skew|crest)$", c)]
CTX = ["ae", "ap", "cum_pass", "t"]
BASE = SENS + CTX
print(f"센서 통계 {len(SENS)}개, 주파수·파형 {len(SPEC)}개, 기본 변수 {len(BASE)}개")
print(f"학습 {tr.sum():,} (그중 CV_last 검증 {val.sum():,}) / 테스트 {te.sum():,} 윈도우")

LB = []                                                           # 리더보드


def metrics(y, p):
    rmse = mean_squared_error(y, p) ** 0.5
    return dict(RMSE=rmse, R2=r2_score(y, p), bias=float(np.mean(p - y)))


def score(name, section, pv, pt, show=True):
    # pv: CV_last 예측(검증 파일), pt: 테스트 예측. Fres_rms 기준
    yt = y_res[te]; k8 = no8[te]; cte = df.cond.to_numpy()[te]
    r = {"모델": name, "구분": section, "CV_last": metrics(y_res[val], pv)["RMSE"] if pv is not None else np.nan,
         "전체": metrics(yt, pt)["RMSE"], "전체 R²": metrics(yt, pt)["R2"],
         "exp08 제외": metrics(yt[k8], pt[k8])["RMSE"], "exp08 제외 R²": metrics(yt[k8], pt[k8])["R2"]}
    r.update({c: metrics(yt[cte == c], pt[cte == c])["RMSE"] for c in CONDS})
    LB.append(r)
    if show:
        print(f"{name:34s} CV_last {r['CV_last']:6.2f} | 전체 {r['전체']:6.2f} (R² {r['전체 R²']:.3f}) | exp08 제외 {r['exp08 제외']:6.2f} (R² {r['exp08 제외 R²']:.3f}) | "
              + " ".join(f"{c}:{r[c]:.1f}" for c in CONDS))
    return r


def ridge(feats, y, log=False, alpha=None, alphas=np.logspace(-3, 4, 8)):
    # 표준화 Ridge. alpha는 CV_last로 선택. fit_all = 검증 파일 제외 학습 모델, tr_all = 전체 학습 모델 (모든 행 예측)
    feats = list(dict.fromkeys(feats))
    t = np.log(y) if log else y; inv = np.exp if log else (lambda v: v)
    def gram(m):
        X = df.loc[m, feats].to_numpy(np.float64); mu, sd = X.mean(0), X.std(0) + 1e-12
        Z = (X - mu) / sd; tm = t[m].mean(); return Z.T @ Z, Z.T @ (t[m] - tm), mu, sd, tm
    G, b, mu, sd, tm = gram(fit)
    Zv = (df.loc[val, feats].to_numpy(np.float64) - mu) / sd
    W = {a: np.linalg.solve(G + a * np.eye(len(b)), b) for a in (alphas if alpha is None else [alpha])}
    a = min(W, key=lambda a: metrics(y[val], inv(Zv @ W[a] + tm))["RMSE"])
    Xall = df[feats].to_numpy(np.float64)
    fit_all = inv(((Xall - mu) / sd) @ W[a] + tm)
    G2, b2, mu2, sd2, tm2 = gram(tr)
    tr_all = inv(((Xall - mu2) / sd2) @ np.linalg.solve(G2 + a * np.eye(len(b2)), b2) + tm2)
    return dict(alpha=a, fit_all=fit_all, tr_all=tr_all, val=fit_all[val], te=tr_all[te], w=W[a], mu=mu, sd=sd, feats=feats)


def ema(p, span=2):
    return pd.Series(p).groupby(GRP).transform(lambda s: s.ewm(span=span, adjust=False).mean()).to_numpy()


LGB_PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.5,
                  bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, num_threads=os.cpu_count())


def lgb_residual(feats, base, y):
    # 기준 모델(fit 파일만 학습)의 잔차를 LightGBM으로 학습, CV_last 조기 종료. 모든 행의 보정값 반환
    feats = list(dict.fromkeys(feats)); r = y - base["fit_all"]
    m = lgb.train(LGB_PARAMS, lgb.Dataset(df.loc[fit, feats].to_numpy(np.float32), r[fit]), 2000,
                  valid_sets=[lgb.Dataset(df.loc[val, feats].to_numpy(np.float32), r[val])], callbacks=[lgb.early_stopping(100, verbose=False)])
    return m.predict(df[feats].to_numpy(np.float32), num_iteration=m.best_iteration), m
""")

md(r"""
## 3. 후보 모델 실험 (기본 변수 64개로 같은 조건 비교)

| 후보 | 이유 |
|---|---|
| Ridge | 10·11주차 최고 모델. 선형이라 학습 범위 밖으로 외삽 가능 |
| Linear SVR | 선형이지만 큰 오차에 덜 민감한 손실(ε-insensitive) |
| TCN (locuslab/TCN 구조) | 11주차 2번 과제에서 고른 오픈소스 모델. 과거 3.2초(윈도우 32개) 센서 시퀀스를 입력으로 받는 인과적 합성곱 |
| Ridge + TCN 잔차 | 외삽은 Ridge, 시간 패턴은 TCN이 맡는 구조 |
| Ridge + LightGBM 잔차 | TCN 잔차를 대신할 빠른 잔차 모델 |
""")
code(r"""
score("평균 예측", "후보 모델", np.full(val.sum(), y_res[tr].mean()), np.full(te.sum(), y_res[tr].mean()))
R_base = ridge(BASE, y_res); print("Ridge alpha:", R_base["alpha"])
score("Ridge", "후보 모델", R_base["val"], R_base["te"])

# Linear SVR: C는 사전 탐색(0.01, 0.1, 1)에서 CV_last로 고른 0.1
sx = StandardScaler().fit(df.loc[fit, BASE]); ym, ys = y_res[fit].mean(), y_res[fit].std()
svr = LinearSVR(C=0.1, epsilon=0.0, dual=True, max_iter=3000, tol=1e-3, random_state=SEED).fit(sx.transform(df.loc[fit, BASE]), (y_res[fit] - ym) / ys)
pv_svr = svr.predict(sx.transform(df.loc[val, BASE])) * ys + ym
sx2 = StandardScaler().fit(df.loc[tr, BASE]); ym2, ys2 = y_res[tr].mean(), y_res[tr].std()
svr2 = LinearSVR(C=0.1, epsilon=0.0, dual=True, max_iter=3000, tol=1e-3, random_state=SEED).fit(sx2.transform(df.loc[tr, BASE]), (y_res[tr] - ym2) / ys2)
score("Linear SVR", "후보 모델", pv_svr, svr2.predict(sx2.transform(df.loc[te, BASE])) * ys2 + ym2)
print(f"{time.time()-T0:.0f}s")
""")
md(r"""
### 3-1. TCN
locuslab/TCN의 `TemporalConvNet`(인과적·팽창 합성곱 + 잔차 연결)을 그대로 옮겼습니다. 입력은 같은 파일 안의 직전 32개 윈도우(3.2초)의 기본 변수 시퀀스이고, 출력은 현재 윈도우의 `Fres_rms`입니다. CPU 실행 시간 때문에 학습 윈도우를 절반만 쓰고 최대 8 epoch(검증 4회 연속 미개선 시 조기 종료)로 제한했습니다.
""")
code(r"""
import torch, torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm
torch.manual_seed(SEED); torch.set_num_threads(max(1, os.cpu_count() - 1))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Chomp1d(nn.Module):
    def __init__(self, s): super().__init__(); self.s = s
    def forward(self, x): return x[:, :, :-self.s].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, n_in, n_out, k, d, dropout=0.1):
        super().__init__(); p = (k - 1) * d
        self.net = nn.Sequential(weight_norm(nn.Conv1d(n_in, n_out, k, padding=p, dilation=d)), Chomp1d(p), nn.ReLU(), nn.Dropout(dropout),
                                 weight_norm(nn.Conv1d(n_out, n_out, k, padding=p, dilation=d)), Chomp1d(p), nn.ReLU(), nn.Dropout(dropout))
        self.down = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else None
    def forward(self, x): return torch.relu(self.net(x) + (x if self.down is None else self.down(x)))


class TCN(nn.Module):
    def __init__(self, n_in, ch=(64, 64, 64, 64)):
        super().__init__()
        self.tcn = nn.Sequential(*[TemporalBlock(n_in if i == 0 else ch[i - 1], c, 3, 2 ** i) for i, c in enumerate(ch)])
        self.head = nn.Linear(ch[-1], 1)
    def forward(self, x): return self.head(self.tcn(x.transpose(1, 2))[:, :, -1]).squeeze(-1)


L = 32
start = pd.Series(np.arange(len(df))).groupby(GRP).transform("min").to_numpy()
SEQ = torch.tensor(np.maximum(np.arange(len(df))[:, None] - np.arange(L - 1, -1, -1)[None, :], start[:, None]), device=DEV)
Xt_ = torch.tensor(StandardScaler().fit(df.loc[fit, BASE]).transform(df[BASE]), dtype=torch.float32, device=DEV)


def train_tcn(target, epochs=8):
    i_fit, i_val = np.where(fit)[0][::2], np.where(val)[0]
    mu, sd = target[fit].mean(), target[fit].std()
    T = torch.tensor((target - mu) / sd, dtype=torch.float32, device=DEV)
    net = TCN(Xt_.shape[1]).to(DEV); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    pred = lambda idx: np.concatenate([net(Xt_[SEQ[b]]).detach().cpu().numpy() for b in np.array_split(idx, max(1, len(idx) // 4096))])
    best, state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train(); t = time.time()
        for b in np.array_split(np.random.permutation(i_fit), max(1, len(i_fit) // 512)):
            opt.zero_grad(); nn.functional.mse_loss(net(Xt_[SEQ[b]]), T[b]).backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = ((pred(i_val) - T[i_val].cpu().numpy()) ** 2).mean()
        print(f"  epoch {ep}: val mse {v:.4f} ({time.time()-t:.0f}s)")
        if v < best: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 4: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad(): out = pred(np.arange(len(df)))
    return out * sd + mu


print("TCN 단독"); p_tcn = train_tcn(y_res)
score("TCN", "후보 모델", p_tcn[val], p_tcn[te])
print("Ridge + TCN 잔차"); c_tcn = train_tcn(y_res - R_base["fit_all"])
score("Ridge + TCN 잔차", "후보 모델", (R_base["fit_all"] + c_tcn)[val], (R_base["tr_all"] + c_tcn)[te])
print(f"{time.time()-T0:.0f}s")
""")
code(r"""
TEMP_BASE = []                                                    # LightGBM 잔차용 시간 변수 (과거 윈도우만 사용)
for c in SENS:
    g = df.groupby("group")[c]
    df[f"{c}_r50"] = g.transform(lambda s: s.rolling(50, min_periods=1).mean()).astype(np.float32)
    df[f"{c}_sd10"] = g.transform(lambda s: s.rolling(10, min_periods=2).std()).fillna(0).astype(np.float32)
    df[f"{c}_d1"] = g.diff().fillna(0).astype(np.float32)
    TEMP_BASE += [f"{c}_r50", f"{c}_sd10", f"{c}_d1"]
c_lgb, m_lgb = lgb_residual(BASE + TEMP_BASE, R_base, y_res)
score("Ridge + LightGBM 잔차", "후보 모델", (R_base["fit_all"] + c_lgb)[val], (R_base["tr_all"] + c_lgb)[te])
print(f"LightGBM {m_lgb.best_iteration} trees, {time.time()-T0:.0f}s")
""")
code(r"""
def lb(section=None):
    t = pd.DataFrame(LB); t = t[t["구분"] == section] if section else t
    return t.drop(columns="구분").round(3).reset_index(drop=True)


def bar(t, title):
    t = t.set_index("모델")[["전체", "exp08 제외"]]
    ax = t.plot.barh(figsize=(9, 0.45 * len(t) + 1), color=["tab:gray", "tab:blue"]); ax.invert_yaxis()
    ax.set(xlabel="테스트 RMSE [N] (낮을수록 좋음)", title=title)
    for p in ax.patches: ax.text(p.get_width() + 1, p.get_y() + p.get_height() / 2, f"{p.get_width():.1f}", va="center", fontsize=7)
    plt.tight_layout(); plt.show()


bar(lb("후보 모델"), "후보 모델 (기본 변수 64개)"); lb("후보 모델")
""")
md(r"""
**해석**
- 선형 모델(Ridge, Linear SVR)이 기본 후보 중 가장 안정적입니다. 둘은 비슷하고, Linear SVR은 큰 오차에 덜 민감해 exp08에서 조금 덜 틀립니다.
- **TCN 단독**은 정상 조건 오차를 크게 줄이지만 exp08 급변 구간에서 크게 틀립니다. 학습 범위 밖을 외삽하지 못하는 신경망의 한계입니다.
- **잔차 구조**(Ridge가 추세, 잔차 모델이 시간 패턴)는 정상 조건을 크게 개선합니다. 같은 Ridge 위에서 **LightGBM 잔차가 TCN 잔차보다 정확하고 훨씬 빠릅니다** → 이후 잔차 모델은 LightGBM을 사용합니다.
- 잔차 모델은 모두 exp08을 악화시킵니다. 정상 구간 패턴으로 학습한 보정이 급변 구간을 더 끌어내립니다.
""")

md(r"""
## 4. vs. AutoML

같은 기본 변수, 같은 분할, **같은 검증 파일(CV_last)** 을 홀드아웃으로 주고 `Fres_rms`에 대해 120초씩 탐색했습니다.
- **FLAML**: LightGBM · XGBoost · RandomForest · ExtraTrees + 선형(ElasticNet, LassoLars)
- **AutoGluon**: `medium_quality`, 기본 모델 + 선형 회귀(LR)
""")
code(r"""
from flaml import AutoML
am = AutoML()
am.fit(df.loc[fit, BASE], y_res[fit], X_val=df.loc[val, BASE], y_val=y_res[val], task="regression", metric="rmse", time_budget=120,
       estimator_list=["lgbm", "xgboost", "rf", "extra_tree", "enet", "lassolars"], retrain_full=True, verbose=0, seed=SEED)
print("FLAML 선택:", am.best_estimator, "| 검증 RMSE", round(am.best_loss, 2))
score("FLAML (트리+선형, 120초)", "AutoML", am.predict(df.loc[val, BASE]), am.predict(df.loc[te, BASE]))

from autogluon.tabular import TabularPredictor
import tempfile
ag = TabularPredictor(label=Y, eval_metric="rmse", path=tempfile.mkdtemp(), verbosity=0).fit(
    df.loc[fit, BASE + [Y]], tuning_data=df.loc[val, BASE + [Y]], time_limit=120, presets="medium_quality",
    use_bag_holdout=False, refit_full=True, hyperparameters={"GBM": {}, "CAT": {}, "XT": {}, "RF": {}, "LR": {}})
print("AutoGluon 최고:", ag.leaderboard(silent=True).model.iloc[0])
score("AutoGluon (medium, 120초)", "AutoML", ag.predict(df.loc[val, BASE]).to_numpy(), ag.predict(df.loc[te, BASE]).to_numpy())
ridge_row = [r for r in LB if r["모델"] == "Ridge"][0]
LB.append({**ridge_row, "구분": "AutoML", "모델": "Ridge (비교)"})
bar(lb("AutoML"), "AutoML vs Ridge (기본 변수 64개)"); lb("AutoML")
""")
md(r"""
**해석**: 두 AutoML 모두 Ridge보다 나쁩니다. 선형 후보를 넣어 줘도 검증 파일에서 트리 모델이 이기는데, 검증 파일은 학습 범위 안(내삽)이라 트리에 유리하기 때문입니다. 테스트는 범위 밖(외삽)이라 트리 계열이 마모 구간을 과소예측합니다. 10·11주차의 결론(**라이브러리보다 외삽 가능한 모델 구조가 중요**)이 확장 데이터셋에서도 그대로 재현됩니다.
""")

md(r"""
## 5. Feature Engineering

### 5-1. 파생변수 생성
| 묶음 | 내용 | 목적 |
|---|---|---|
| 조건 상호작용 | 센서 × ae, 센서 × ap | 조건마다 2–3배 다른 힘의 크기를 선형 모델이 표현 |
| 시간 | 1초 이동평균, 1초 이동평균 × ae·ap (과거만 사용) | 순간 노이즈 감소 |
| 주파수 | 날 통과 주파수 성분·대역 에너지·파형 통계 (1-1) | 진동 스펙트럼 정보 |
| 변환 | **log 타깃** + log(ae), log(ap) | 마모 후반의 지수적 증가 |
| 선택 | 센서 묶음 제거 (음향, Y축 전류 등) | 불필요한 센서 제거 |
""")
code(r"""
# Z축 전류 3상 크기 (회전자 각도와 무관한 부하 성분)
for st in ("rms", "std"):
    df[f"Z_Current_3p_{st}"] = np.sqrt(sum(df[f"Z_Current_{p}_{st}"].astype(np.float64) ** 2 for p in "RST")).astype(np.float32)
Z3P = ["Z_Current_3p_rms", "Z_Current_3p_std"]
SENS_Z = [c for c in SENS if not c.startswith("Z_Current")] + Z3P            # Z축 상별 → 3상 크기
INTER, R10, R10I = [], [], []
for c in SENS + Z3P:
    df[f"{c}*ae"], df[f"{c}*ap"] = (df[c] * df.ae).astype(np.float32), (df[c] * df.ap).astype(np.float32)
    df[f"{c}_r10"] = df.groupby("group")[c].transform(lambda s: s.rolling(10, min_periods=1).mean()).astype(np.float32)
    df[f"{c}_r10*ae"], df[f"{c}_r10*ap"] = (df[f"{c}_r10"] * df.ae).astype(np.float32), (df[f"{c}_r10"] * df.ap).astype(np.float32)
    INTER += [f"{c}*ae", f"{c}*ap"]; R10.append(f"{c}_r10"); R10I += [f"{c}_r10*ae", f"{c}_r10*ap"]
df["log_ae"], df["log_ap"] = np.log(df.ae), np.log(df.ap)
for ch in sorted({c.rsplit("_", 1)[0] for c in SENS}):
    rms = df[f"{ch}_rms"] + 1e-9
    df[f"{ch}_std/rms"], df[f"{ch}_p2p/rms"] = (df[f"{ch}_std"] / rms).astype(np.float32), (df[f"{ch}_p2p"] / rms).astype(np.float32)
RATIO = [c for c in df.columns if c.endswith(("_std/rms", "_p2p/rms"))]
def expand(sens, roll_inter=True):
    f = list(sens) + [f"{c}*{k}" for c in sens for k in ("ae", "ap")] + [f"{c}_r10" for c in sens]
    return f + ([f"{c}_r10*{k}" for c in sens for k in ("ae", "ap")] if roll_inter else [])
D_RAW = expand(SENS) + CTX                                                   # 변형 D (Z 상별)
I_RAW = expand(SENS, False) + CTX + ["log_ae", "log_ap"]                    # 변형 I (Z 상별, log 타깃)
D_FEATS = expand(SENS_Z) + CTX                                               # 변형 D (Z 3상 크기)
I_FEATS = expand(SENS_Z, False) + CTX + ["log_ae", "log_ap"]                # 변형 I (Z 3상 크기)
print(f"D {len(D_FEATS)}개, I {len(I_FEATS)}개, 주파수 {len(SPEC)}개, 비율 {len(RATIO)}개")
""")
md(r"""
### 5-1-1. 발견: Z축 전류의 상별 값은 파일마다 주기적으로 바뀜
Z축은 가공 중 거의 멈춰 있어 모터에 **위치 유지(홀딩) 전류**가 흐릅니다. 이 전류가 R/S/T 상에 나뉘는 비율은 멈춘 **회전자 각도**로 정해지고, 각도는 파일마다 바뀝니다. 그래서 상별 값은 절삭력과 무관하게 약 5파일 주기로 반복됩니다. 위상과 무관한 **3상 크기 √(R²+S²+T²)** 로 바꾸면 이 주기 성분이 사라집니다.
""")
code(r"""
g = df[df.cond == "exp06"].groupby("cum_pass")[["Z_Current_R_rms", "Z_Current_S_rms", "Z_Current_T_rms", "Z_Current_3p_rms", "Fz_rms"]].median()
fig, ax = plt.subplots(figsize=(10, 3.4)); a2 = ax.twinx()
for c, col in zip(["Z_Current_R_rms", "Z_Current_S_rms", "Z_Current_T_rms"], ["tab:blue", "tab:green", "tab:purple"]): ax.plot(g.index, g[c], "-o", ms=3, c=col, label=c)
ax.plot(g.index, g.Z_Current_3p_rms, "k-s", ms=4, lw=2, label="3상 크기"); a2.plot(g.index, g.Fz_rms, "r--", label="Fz_rms (오른쪽 축)")
ax.set(xlabel="누적 Pass", ylabel="Z축 전류 RMS 중앙값", title="exp06: Z축 상별 전류는 주기적으로 바뀌고, 3상 크기는 일정"); a2.set_ylabel("Fz_rms [N]")
ax.legend(fontsize=7, loc="upper left"); a2.legend(fontsize=7, loc="upper right"); plt.tight_layout(); plt.show()
""")

md(r"""
### 5-2. 선택 · 변환 · 주파수 비교 (Ridge, `Fres_rms`)
""")
code(r"""
nos = lambda fs: [c for c in fs if not c.startswith("SOUND1")]
VARIANTS = {
    "기본 (64)": (BASE, False),
    "[선택] 음향 제외": (nos(BASE), False),
    "[선택] 전류만": ([c for c in SENS if "Current" in c or c.startswith("Spindle_C")] + CTX, False),
    "[선택] 가속도 제외": ([c for c in SENS if not c.startswith("ACC")] + CTX, False),
    "[변환] + 조건 상호작용": (SENS + INTER + CTX, False),
    "[변환] + 상호작용 + 1초 이동평균": (SENS + INTER + R10 + CTX, False),
    "[변환] D: + 이동평균 × 조건": (D_RAW, False),
    "[주파수] + 주파수 특징": (SENS + SPEC + CTX, False),
    "[주파수] D + 주파수": (D_RAW + SPEC, False),
    "[변환] I: log 타깃 + 상호작용 + 이동평균": (I_RAW, True),
    "[선택·변환] D, Z축 전류 → 3상 크기": (D_FEATS, False),
    "[선택·변환] I, Z축 전류 → 3상 크기": (I_FEATS, True),
}
FE = {}
for name, (feats, lg) in VARIANTS.items():
    FE[name] = ridge(feats, y_res, log=lg)
    score(name + f" [{len(set(feats))}]", "FE 변수", FE[name]["val"], FE[name]["te"])
print(f"{time.time()-T0:.0f}s")
""")
code(r"""
t = lb("FE 변수")
fig, ax = plt.subplots(figsize=(10, 5))
xx = np.arange(len(t)); ax.barh(xx - 0.2, t["전체"], 0.4, label="전체", color="tab:gray"); ax.barh(xx + 0.2, t["exp08 제외"], 0.4, label="exp08 제외", color="tab:blue")
ax.set_yticks(xx, t["모델"], fontsize=8); ax.invert_yaxis(); ax.legend(); ax.set(xlabel="테스트 RMSE [N]", title="Feature Engineering 변형 (Ridge)")
plt.tight_layout(); plt.show(); t
""")
md(r"""
**해석**
- **선택**: 음향은 빼도 거의 변화가 없고(93.5 → 93.3 N), 전류만 쓰거나 가속도를 빼면 크게 나빠집니다(102 N) → 가속도가 핵심 센서입니다.
- **변환**: 가장 큰 개선은 **센서 × 가공 조건 상호작용**입니다(조건마다 다른 힘의 크기를 표현). 이동평균과 이동평균 × 조건을 더한 **D**가 정상 조건 최고입니다.
- **log 타깃(I)** 은 정상 조건에서는 D보다 나쁘지만 **exp08 급변을 가장 잘 따라가** 전체 기준 최고입니다. 마모 후반의 지수적 증가 모양에 맞기 때문입니다.
- **주파수 특징**은 기본 변수에 더하면 정상 조건이 좋아지지만(39.0 → 28.3 N) 전체는 나빠지고, D에 더하면 둘 다 나빠집니다. 상호작용·이동평균이 이미 그 정보를 담고 있어 변수만 늘고 외삽이 불안정해지기 때문입니다.
- **Z축 전류를 3상 크기로 바꾸면** D와 I 모두 좋아집니다. 상별 값의 파일 주기 패턴에 모델이 과적합하던 것을 없앤 효과입니다. 이후 단계는 이 구성을 씁니다.
""")

md(r"""
### 5-3. 잔차 보정: D에는 LightGBM, I에는 평활화
""")
code(r"""
nz = lambda fs: [c for c in fs if not re.match(r"Z_Current_[RST]_", c)]
c_D, _ = lgb_residual(D_FEATS + nz(TEMP_BASE + RATIO), FE["[선택·변환] D, Z축 전류 → 3상 크기"], y_res)
RD = FE["[선택·변환] D, Z축 전류 → 3상 크기"]; RI = FE["[선택·변환] I, Z축 전류 → 3상 크기"]
score("D + LightGBM 잔차", "잔차·앙상블", (RD["fit_all"] + c_D)[val], (RD["tr_all"] + c_D)[te])
score("I + 평활화 (EMA)", "잔차·앙상블", ema(RI["fit_all"])[val], ema(RI["tr_all"])[te])
dv, dt = (RD["fit_all"] + c_D)[val], (RD["tr_all"] + c_D)[te]; iv, it = ema(RI["fit_all"])[val], ema(RI["tr_all"])[te]
from scipy.optimize import nnls
w, _ = nnls(np.c_[dv, iv], y_res[val]); w = w / w.sum()
score(f"앙상블: CV_last 가중 (D {w[0]:.2f} : I {w[1]:.2f})", "잔차·앙상블", np.c_[dv, iv] @ w, np.c_[dt, it] @ w)
score("앙상블: 단순 평균", "잔차·앙상블", (dv + iv) / 2, (dt + it) / 2)
score("앙상블: max(D, I)", "잔차·앙상블", np.maximum(dv, iv), np.maximum(dt, it))
""")
md(r"""
- 잔차 LightGBM은 D의 정상 조건 오차를 더 줄이지만, exp08은 악화시킵니다. I에는 잔차 대신 짧은 평활화만 씁니다.
- **고정 가중치 앙상블의 한계**: 필요한 가중치가 구간마다 정반대(정상 → D, 급변 → I)입니다. 게다가 CV_last 검증 파일에는 급변이 없어서 CV_last로 고른 가중치는 I를 거의 쓰지 않습니다.
""")

md(r"""
### 5-4. 축별 분해 + 센서 묶음 SHAP

exp08 문제는 거의 전부 **Fz**에서 생깁니다. 그래서 Fx, Fy, Fz를 따로 예측해 √(Fx² + Fy² + Fz²)로 합칩니다(`Fres_rms`와 수학적으로 같음).

**SHAP 주의점**: 거의 같은 변수(std·rms, ×ae·×ap 등)가 많고 alpha가 작아, 개별 변수 SHAP은 서로 상쇄되는 큰 ± 계수 때문에 순위가 불안정했습니다. 그래서 **같은 센서에서 나온 모든 파생 열의 SHAP 값을 샘플마다 합산(센서 묶음 SHAP)** 해 센서 단위 기여도를 봅니다. 선형 모델의 SHAP은 φ = w·(z − E[z])로 정확히 계산됩니다.
""")
code(r"""
AXSM = {"Fx_rms": True, "Fy_rms": False, "Fz_rms": True}                  # Fx·Fz는 평활화
chan = lambda c: (re.match(r"(Z_Current_3p|Spindle_C_[RST]|[XYZ]_Current_[RST]|ACC_[12]|SOUND1)", c) or [None, "조건·문맥"])[1] if c not in CTX + ["log_ae", "log_ap"] else "조건·문맥"


def axis_I(feats):
    out = {}
    for ax, sm in AXSM.items():
        m = ridge(feats, df[ax].to_numpy(np.float64), log=True)
        out[ax] = (ema(m["fit_all"]) if sm else m["fit_all"], ema(m["tr_all"]) if sm else m["tr_all"], m)
    return out


def combine(parts):
    pv = np.sqrt(sum(np.clip(p[0], 0, None) ** 2 for p in parts.values())); pt = np.sqrt(sum(np.clip(p[1], 0, None) ** 2 for p in parts.values()))
    return pv[val], pt[te]


A15 = axis_I(I_FEATS)
score("축별 I (센서 13개 + Z 3상 크기)", "축별·SHAP", *combine(A15))
gs = {}
for ax, (_, _, m) in A15.items():
    Z = (df.loc[fit, m["feats"]].sample(20000, random_state=SEED).to_numpy(np.float64) - m["mu"]) / m["sd"]
    S = (Z - Z.mean(0)) * m["w"]                                                   # 선형 SHAP (log 공간)
    ch = np.array([chan(c) for c in m["feats"]])
    gs[ax] = {g: np.abs(S[:, ch == g].sum(1)).mean() for g in np.unique(ch)}
GS = pd.DataFrame(gs); GS["정규화 합"] = (GS / GS.sum()).sum(1); GS = GS.sort_values("정규화 합", ascending=False)
ax = GS["정규화 합"].plot.barh(figsize=(8, 5), color=["tab:red" if i == "SOUND1" else "tab:blue" for i in GS.index]); ax.invert_yaxis()
ax.set(xlabel="센서 묶음 SHAP (축별 정규화 합)", title="센서별 기여도 (축별 log-Ridge)"); plt.tight_layout(); plt.show()
GS.round(3)
""")
code(r"""
order = [g for g in GS.index[::-1] if g != "조건·문맥"]                      # 약한 센서부터 제거
kept, elim = [g for g in GS.index if g != "조건·문맥"], []
elim.append(dict(n=len(kept), dropped="(전체)", kept=list(kept), **{k: v for k, v in LB[-1].items() if k in ("CV_last", "전체", "exp08 제외")}))
for g in order[:-1]:
    kept.remove(g)
    r = score(f"센서 {len(kept)}개 (−{g})", "센서 제거", *combine(axis_I([c for c in I_FEATS if chan(c) in kept + ['조건·문맥']])), show=False)
    elim.append(dict(n=len(kept), dropped=g, kept=list(kept), CV_last=r["CV_last"], 전체=r["전체"], **{"exp08 제외": r["exp08 제외"]}))
E = pd.DataFrame(elim)
BEST = E.loc[E.CV_last.idxmin()]; SEL = BEST.kept
print(f"CV_last 최저: 센서 묶음 {BEST.n}개 (CV_last {BEST.CV_last:.2f}) → 최종 센서: {SEL}")
fig, ax = plt.subplots(figsize=(10, 3.8))
for col, c in (("CV_last", "tab:orange"), ("전체", "tab:gray"), ("exp08 제외", "tab:blue")): ax.plot(E.n, E[col], "-o", ms=4, label=col, color=c)
ax.invert_xaxis(); ax.set(xlabel="남긴 센서 수", ylabel="RMSE [N]", title="센서 묶음 제거 (축별 I)"); ax.legend()
for _, r in E.iterrows(): ax.annotate(r.dropped.replace("(전체)", ""), (r.n, r["전체"]), fontsize=6, rotation=45)
plt.tight_layout(); plt.show(); E.drop(columns="kept").round(2)
""")
md(r"""
- 막대가 클수록 축별 log-Ridge 예측에 대한 센서의 기여가 큽니다(값은 위 표). 음향(SOUND1, 빨간색)의 기여는 작은 쪽입니다.
- 최종 센서 구성은 **CV_last가 가장 낮은 단계**로 자동 선택합니다(위 출력). 테스트 점수는 선택에 쓰지 않습니다.
- 센서를 너무 많이 빼면 정상 조건이 나빠집니다. 아주 적은 센서에서 전체 점수가 낮아지는 구간은 모델이 약해져 exp08을 우연히 덜 틀리는 것이고 CV_last도 나빠지므로 채택하지 않습니다.
""")

md(r"""
### 5-5. 최종 하이브리드 H2 (선택된 센서, Z축 3상 크기)

- **I 계열**: 축별 log-Ridge (+ Fx·Fz 평활화) → 급변(마모 가속) 구간 담당
- **D 계열**: 축별 Ridge D + LightGBM 잔차 → 정상 구간 담당
- **외삽 게이트(사전 설정)**: ext = 누적 Pass ÷ 그 조건의 학습 최대 누적 Pass. I 가중치 w = clip(ext − 1, 0, 1). 학습 범위 끝에서 0, 공구를 학습 때의 두 배 쓰면 1. 힘 센서 없이 계산 가능하며 기준값은 테스트를 보기 전에 정했습니다.
""")
code(r"""
keepf = lambda fs: [c for c in fs if chan(c) in SEL + ["조건·문맥"]]
D14, I14 = keepf(D_FEATS), keepf(I_FEATS)
L14 = list(dict.fromkeys(D14 + keepf(nz(TEMP_BASE + RATIO))))
print(f"최종 변수: D {len(D14)}개, I {len(I14)}개, LightGBM {len(L14)}개")
ext = (df.cum_pass / df.cond.map(df[tr].groupby("cond").cum_pass.max())).to_numpy()
wg = np.clip(ext - 1.0, 0, 1)
PI, PD = {}, {}
for ax, sm in AXSM.items():
    y = df[ax].to_numpy(np.float64)
    mI = ridge(I14, y, log=True); PI[ax] = (ema(mI["fit_all"]) if sm else mI["fit_all"], ema(mI["tr_all"]) if sm else mI["tr_all"])
    mD = ridge(D14, y); cD, gbm = lgb_residual(L14, mD, y); PD[ax] = (mD["fit_all"] + cD, mD["tr_all"] + cD)
    print(f"{ax}: I alpha {mI['alpha']:g}, D alpha {mD['alpha']:g}, LightGBM {gbm.best_iteration} trees")
score("H0 축별 I (선택 센서)", "최종", *combine(PI))
score("H1 축별 D + LightGBM (선택 센서)", "최종", *combine(PD))
H2 = {ax: ((1 - wg) * PD[ax][0] + wg * PI[ax][0], (1 - wg) * PD[ax][1] + wg * PI[ax][1]) for ax in AXSM}
score("H2 하이브리드 (외삽 게이트 1→2) ★", "최종", *combine(H2))
H3 = {ax: (H2[ax] if ax == "Fz_rms" else PD[ax]) for ax in AXSM}
score("H3 Fz에만 게이트", "최종", *combine(H3))
print(f"{time.time()-T0:.0f}s")
""")
code(r"""
pt_final = combine(H2)[1]; pt_d = combine(PD)[1]; pt_i = combine(PI)[1]
T = df[te][["cond", "cum_pass", "t", Y]].assign(H2=pt_final, D=pt_d, I=pt_i).reset_index(drop=True)
fig, axs = plt.subplots(1, 4, figsize=(16, 3.6), sharey=False)
for a, (c, g) in zip(axs, T.groupby("cond")):
    m = g.groupby("cum_pass")[[Y, "D", "I", "H2"]].median()
    a.plot(m.index, m[Y], "k-o", ms=4, label="실제"); a.plot(m.index, m.D, "--", c="tab:blue", label="D 계열")
    a.plot(m.index, m.I, "--", c="tab:orange", label="I 계열"); a.plot(m.index, m.H2, "-s", ms=3, c="tab:red", label="H2")
    a.set(title=LABEL[c], xlabel="누적 Pass (테스트)"); a.grid(alpha=0.3)
axs[0].set_ylabel("Fres_rms 파일별 중앙값 [N]"); axs[0].legend(fontsize=7); plt.tight_layout()
os.makedirs("results", exist_ok=True); fig.savefig("results/week12_final_pred.png", dpi=200, bbox_inches="tight"); plt.show()

fig, ax = plt.subplots(figsize=(5, 5))
k8 = (T.cond != "exp08").to_numpy(); s = np.random.RandomState(0).rand(len(T)) < 0.15
ax.scatter(T[Y][s & k8], T.H2[s & k8], s=2, alpha=0.3, label="정상 조건"); ax.scatter(T[Y][s & ~k8], T.H2[s & ~k8], s=2, alpha=0.3, c="tab:red", label="exp08")
lim = [0, T[Y].max() * 1.05]; ax.plot(lim, lim, "k--", lw=1); ax.set(xlim=lim, ylim=lim, xlabel="실제 Fres_rms [N]", ylabel="H2 예측 [N]", title="H2 테스트 예측 (15% 샘플)")
ax.legend(); plt.tight_layout(); plt.show()
""")

md(r"""
## 6. 결과 요약
""")
code(r"""
F = pd.DataFrame(LB).drop_duplicates("모델", keep="last")
cols = ["구분", "모델", "CV_last", "전체", "전체 R²", "exp08 제외", "exp08 제외 R²"] + CONDS
F = F[F["구분"].isin(["후보 모델", "AutoML", "잔차·앙상블", "최종"]) | F["모델"].str.startswith(("기본", "[변환] D", "[변환] I", "[선택·변환]"))][cols]
print(f"테스트 구간 평균 힘: 전체 {y_res[te].mean():.0f} N, 정상 조건 {y_res[te & no8].mean():.0f} N, exp08 {y_res[te & ~no8].mean():.0f} N")
print(f"총 실행 시간 {(time.time()-T0)/60:.1f}분")
pd.DataFrame(LB).to_csv("results/week12_leaderboard.csv", index=False)
F.round(2).reset_index(drop=True)
""")
md(r"""
### 최종 결론

| 테스트 RMSE [N] (R²) | 전체 (4개 조건) | 정상 조건 (exp08 제외) |
|---|---|---|
| 기준 Ridge (기본 변수 64개) | 93.5 (0.60) | 39.0 (0.77) |
| 최고 AutoML (FLAML) | 115.8 (0.39) | 45.0 (0.69) |
| H1 축별 D + LightGBM 잔차 | 84.0 (0.68) | 14.8 (0.967) |
| H0 축별 log-Ridge | 55.3 (0.86) | 23.1 (0.92) |
| **최종 H2 하이브리드** | **64.4 (0.81)** | **13.8 (0.971)** |

H2는 기준 Ridge 대비 전체 오차 31%, 정상 조건 오차 65%를 줄였습니다. 정상 조건에서는 D 계열 단독(H1)보다도 좋고, exp08 급변 구간은 D 계열보다 41 N 덜 틀립니다. 정상 조건 오차 13.8 N은 평균 힘(276 N)의 약 5%입니다.

1. **확장된 데이터셋**: 4개 가공 조건 모두 "평탄 → 마모 후 증가" 패턴이며, 조건마다 힘 크기가 2–3배 다릅니다. exp08은 Fz 급변(공구 손상 추정) 구간이 테스트에 있습니다.
2. **후보 모델**: 선형 모델이 외삽에 강하고, TCN·트리는 학습 범위 밖에서 과소예측합니다. 잔차 구조에서는 LightGBM이 TCN보다 정확하고 빠릅니다.
3. **vs. AutoML**: FLAML·AutoGluon 모두 같은 변수의 Ridge보다 나쁩니다. 검증 파일이 내삽 구간이라 트리를 고르기 때문입니다.
4. **Feature Engineering**: 센서 × 조건 상호작용이 가장 큰 개선이고, log 타깃은 급변 구간에, 이동평균·잔차는 정상 구간에 효과적입니다. Z축 상별 전류의 파일 주기 패턴을 발견해 3상 크기로 바꿨고, 센서 묶음 SHAP + CV_last 기반 제거로 음향을 제외했습니다. 주파수 특징은 상호작용 변수 위에서는 효과가 없었습니다.
5. **최종 H2**: 축별로 정상 구간 모델(D)과 급변 대응 모델(I)을 사전 설정 외삽 게이트로 섞어, 정상 조건과 전체 모두에서 기준 대비 크게 개선했습니다(위 표).

**한계**: exp08 Fz 급변은 센서에 거의 드러나지 않아 어떤 모델도 충분히 맞추지 못합니다. 게이트의 근거(공구를 많이 쓸수록 지수형 모델을 신뢰)는 물리적 가정이며 다른 공구·조건에서 검증이 필요합니다.
""")

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "week12_CNC_final_modeling.ipynb")
print("written", len(cells), "cells")
