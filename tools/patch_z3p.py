"""One-off patch of make_week12_nb.py: Z current per-phase → 3-phase magnitude, CV_last-selected sensors."""
p = "tools/make_week12_nb.py"; s = open(p, encoding="utf-8").read()


def rep(old, new):
    global s
    assert old in s, old[:80]
    s = s.replace(old, new)


rep('''INTER, R10, R10I = [], [], []
for c in SENS:''', '''# Z축 전류 3상 크기 (회전자 각도와 무관한 부하 성분)
for st in ("rms", "std"):
    df[f"Z_Current_3p_{st}"] = np.sqrt(sum(df[f"Z_Current_{p}_{st}"].astype(np.float64) ** 2 for p in "RST")).astype(np.float32)
Z3P = ["Z_Current_3p_rms", "Z_Current_3p_std"]
SENS_Z = [c for c in SENS if not c.startswith("Z_Current")] + Z3P            # Z축 상별 → 3상 크기
INTER, R10, R10I = [], [], []
for c in SENS + Z3P:''')

rep('''D_FEATS = SENS + INTER + R10 + R10I + CTX                                    # 변형 D
I_FEATS = SENS + INTER + R10 + CTX + ["log_ae", "log_ap"]                   # 변형 I (log 타깃)''',
    '''def expand(sens, roll_inter=True):
    f = list(sens) + [f"{c}*{k}" for c in sens for k in ("ae", "ap")] + [f"{c}_r10" for c in sens]
    return f + ([f"{c}_r10*{k}" for c in sens for k in ("ae", "ap")] if roll_inter else [])
D_RAW = expand(SENS) + CTX                                                   # 변형 D (Z 상별)
I_RAW = expand(SENS, False) + CTX + ["log_ae", "log_ap"]                    # 변형 I (Z 상별, log 타깃)
D_FEATS = expand(SENS_Z) + CTX                                               # 변형 D (Z 3상 크기)
I_FEATS = expand(SENS_Z, False) + CTX + ["log_ae", "log_ap"]                # 변형 I (Z 3상 크기)''')

rep('''md(r"""
### 5-2. 선택 · 변환 · 주파수 비교 (Ridge, `Fres_rms`)
""")''', '''md(r"""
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
""")''')

rep('''    "[변환] D: + 이동평균 × 조건": (D_FEATS, False),
    "[주파수] + 주파수 특징": (SENS + SPEC + CTX, False),
    "[주파수] D + 주파수": (D_FEATS + SPEC, False),
    "[변환] I: log 타깃 + 상호작용 + 이동평균": (I_FEATS, True),''',
    '''    "[변환] D: + 이동평균 × 조건": (D_RAW, False),
    "[주파수] + 주파수 특징": (SENS + SPEC + CTX, False),
    "[주파수] D + 주파수": (D_RAW + SPEC, False),
    "[변환] I: log 타깃 + 상호작용 + 이동평균": (I_RAW, True),
    "[선택·변환] D, Z축 전류 → 3상 크기": (D_FEATS, False),
    "[선택·변환] I, Z축 전류 → 3상 크기": (I_FEATS, True),''')

rep('''- **주파수 특징**은 추가해도 개선이 없거나 나빠집니다. 0.1초 통계에 이미 진폭 정보가 충분하고, 변수만 늘어 외삽이 불안정해집니다.
""")''', '''- **주파수 특징**은 추가해도 개선이 없거나 나빠집니다. 0.1초 통계에 이미 진폭 정보가 충분하고, 변수만 늘어 외삽이 불안정해집니다.
- **Z축 전류를 3상 크기로 바꾸면** D와 I 모두 좋아집니다. 상별 값의 파일 주기 패턴에 모델이 과적합하던 것을 없앤 효과입니다. 이후 단계는 이 구성을 씁니다.
""")''')

rep('''RD = FE["[변환] D: + 이동평균 × 조건"]; RI = FE["[변환] I: log 타깃 + 상호작용 + 이동평균"]''',
    '''RD = FE["[선택·변환] D, Z축 전류 → 3상 크기"]; RI = FE["[선택·변환] I, Z축 전류 → 3상 크기"]''')
rep('''c_D, _ = lgb_residual(D_FEATS + TEMP_BASE + RATIO, FE["[변환] D: + 이동평균 × 조건"], y_res)''',
    '''nz = lambda fs: [c for c in fs if not re.match(r"Z_Current_[RST]_", c)]
c_D, _ = lgb_residual(D_FEATS + nz(TEMP_BASE + RATIO), FE["[선택·변환] D, Z축 전류 → 3상 크기"], y_res)''')

rep('''re.match(r"(Spindle_C_[RST]|[XYZ]_Current_[RST]|ACC_[12]|SOUND1)", c)''',
    '''re.match(r"(Z_Current_3p|Spindle_C_[RST]|[XYZ]_Current_[RST]|ACC_[12]|SOUND1)", c)''')
rep('''score("축별 I (센서 15개)", "축별·SHAP", *combine(A15))''', '''score("축별 I (센서 13개 + Z 3상 크기)", "축별·SHAP", *combine(A15))''')

rep('''elim.append(dict(n=len(kept), dropped="(전체)", **{k: v for k, v in LB[-1].items() if k in ("CV_last", "전체", "exp08 제외")}))''',
    '''elim.append(dict(n=len(kept), dropped="(전체)", kept=list(kept), **{k: v for k, v in LB[-1].items() if k in ("CV_last", "전체", "exp08 제외")}))''')
rep('''    elim.append(dict(n=len(kept), dropped=g, CV_last=r["CV_last"], 전체=r["전체"], **{"exp08 제외": r["exp08 제외"]}))
E = pd.DataFrame(elim)''', '''    elim.append(dict(n=len(kept), dropped=g, kept=list(kept), CV_last=r["CV_last"], 전체=r["전체"], **{"exp08 제외": r["exp08 제외"]}))
E = pd.DataFrame(elim)
BEST = E.loc[E.CV_last.idxmin()]; SEL = BEST.kept
print(f"CV_last 최저: 센서 묶음 {BEST.n}개 (CV_last {BEST.CV_last:.2f}) → 최종 센서: {SEL}")''')
rep('''plt.tight_layout(); plt.show(); E.round(2)''', '''plt.tight_layout(); plt.show(); E.drop(columns="kept").round(2)''')
rep('''- 음향을 빼면 **CV_last·전체·정상 조건이 모두 좋아집니다** → CV_last 기준으로 센서 14개를 채택합니다(테스트를 보고 고른 것이 아님).
- 센서를 더 빼면 정상 조건이 나빠집니다. 아주 적은 센서에서 전체 점수가 낮아지는 구간은 모델이 약해져 exp08을 우연히 덜 틀리는 것이고 CV_last도 나빠지므로 채택하지 않습니다.''',
    '''- 최종 센서 구성은 **CV_last가 가장 낮은 단계**로 자동 선택합니다(위 출력). 테스트 점수는 선택에 쓰지 않습니다.
- 센서를 너무 많이 빼면 정상 조건이 나빠집니다. 아주 적은 센서에서 전체 점수가 낮아지는 구간은 모델이 약해져 exp08을 우연히 덜 틀리는 것이고 CV_last도 나빠지므로 채택하지 않습니다.''')
rep('''- **가속도 1(ACC_1)과 Z축 전류 3상이 핵심**입니다. Fx·Fz는 Z축 전류, Fy는 가속도 1이 주도합니다. **음향(SOUND1)은 기여가 거의 0**입니다.''',
    '''- 막대가 클수록 축별 log-Ridge 예측에 대한 센서의 기여가 큽니다(값은 위 표). 음향(SOUND1, 빨간색)의 기여는 작은 쪽입니다.''')

rep('''D14, I14 = nos(D_FEATS), nos(I_FEATS)
L14 = list(dict.fromkeys(D14 + nos(TEMP_BASE) + nos(RATIO)))''',
    '''keepf = lambda fs: [c for c in fs if chan(c) in SEL + ["조건·문맥"]]
D14, I14 = keepf(D_FEATS), keepf(I_FEATS)
L14 = list(dict.fromkeys(D14 + keepf(nz(TEMP_BASE + RATIO))))
print(f"최종 변수: D {len(D14)}개, I {len(I14)}개, LightGBM {len(L14)}개")''')
s = s.replace('score("H0 축별 I (센서 14개)"', 'score("H0 축별 I (선택 센서)"').replace('score("H1 축별 D + LightGBM (센서 14개)"', 'score("H1 축별 D + LightGBM (선택 센서)"')
s = s.replace("### 5-5. 최종 하이브리드 H2 (센서 14개)", "### 5-5. 최종 하이브리드 H2 (선택된 센서, Z축 3상 크기)")
s = s.replace("| 최종 모델 | **H2 하이브리드**: 축별 log-Ridge(I) + 축별 Ridge+LightGBM 잔차(D), 센서 14개, 사전 설정 외삽 게이트 |",
              "| 최종 모델 | **H2 하이브리드**: 축별 log-Ridge(I) + 축별 Ridge+LightGBM 잔차(D), Z축 전류 3상 크기·CV_last로 고른 센서, 사전 설정 외삽 게이트 |")
open(p, "w", encoding="utf-8").write(s)
print("patched")
