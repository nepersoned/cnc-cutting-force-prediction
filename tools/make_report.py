"""1-page PDF summary for week 12, numbers pulled from the executed notebook's leaderboard.

python tools/make_report.py [colab_url]
Inputs : results/week12_leaderboard.csv, results/week12_final_pred.png, week12_CNC_final_modeling_완성.ipynb
Output : 12주차_모델링결과요약_10팀.pdf
"""
import json, re, sys
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepInFrame, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

COLAB = sys.argv[1] if len(sys.argv) > 1 else "(Colab 링크)"
pdfmetrics.registerFont(TTFont("Malgun", "C:/Windows/Fonts/malgun.ttf"))
pdfmetrics.registerFont(TTFont("MalgunB", "C:/Windows/Fonts/malgunbd.ttf"))
LB = pd.read_csv("results/week12_leaderboard.csv").drop_duplicates("모델", keep="last")


def row(prefix):
    r = LB[LB["모델"] == prefix]
    if not len(r): r = LB[LB["모델"].str.startswith(prefix)]
    assert len(r), prefix
    return r.iloc[-1]


def f(prefix, col="전체"): return f"{row(prefix)[col]:.1f}"
def r2(prefix, col="전체 R²"): return f"{row(prefix)[col]:.2f}"


# selected sensors from the executed notebook output
nb = json.load(open("week12_CNC_final_modeling_완성.ipynb", encoding="utf-8"))
txt = "".join("".join(o.get("text", "")) for c in nb["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []) if o.get("output_type") == "stream")
m = re.search(r"CV_last 최저: 센서 묶음 (\d+)개.*?최종 센서: (\[.*?\])", txt)
n_sel, sel = (m.group(1), re.findall(r"'([^']+)'", m.group(2))) if m else ("?", [])
dropped = [s for s in ["SOUND1", "ACC_2", "Y_Current_R", "Y_Current_S", "Y_Current_T", "Spindle_C_R", "Spindle_C_S", "Spindle_C_T",
                       "X_Current_R", "X_Current_S", "X_Current_T", "ACC_1", "Z_Current_3p"] if s not in sel]
dropped_txt = ", ".join(dropped) if dropped else "없음"

base, sty = "Malgun", {}
S = lambda name, size, bold=False, color=colors.black, lead=None, **kw: ParagraphStyle(
    name, fontName="MalgunB" if bold else base, fontSize=size, leading=lead or size * 1.32, textColor=color, **kw)
H = S("h", 14.5, True, colors.HexColor("#1f3b6f"))
SUB = S("sub", 8, color=colors.HexColor("#555555"))
SEC = S("sec", 10.2, True, colors.HexColor("#1f3b6f"), spaceBefore=3, spaceAfter=1)
B = S("b", 8.7, leftIndent=8, bulletIndent=0)
P = lambda t, st=B: Paragraph(t, st)
bul = lambda t: Paragraph(t, B, bulletText="•")

H2n, H1n, H0n = "H2 하이브리드", "H1 축별 D", "H0 축별 I"
story = [
    P("12주차 모델링 결과 요약: CNC 밀링 절삭력(합력 RMS) 예측", H),
    P(f"빅데이터 모델링 10팀 (배진형 · 한지원 · 서윤국) &nbsp;|&nbsp; Colab: {COLAB}", SUB),
    Spacer(1, 3),
    P("<b>설정</b> 타깃 <b>Fres_rms</b>(0.1초 윈도우 합력 RMS, 절삭 구간) · 지표 <b>RMSE [N]</b> · 조건별 앞 70% 파일 학습 → 뒤 30% 테스트"
      "(공구 마모가 더 진행된 구간, 외삽) · 하이퍼파라미터는 각 조건의 마지막 학습 파일(<b>CV_last</b>)로만 선택 · "
      "<b>전체</b> = 4개 조건, <b>정상</b> = exp08 제외 3개 조건", B),

    P("1. 확장된 데이터셋 포함 모델링", SEC),
    bul("최종 데이터 4개 조건(ae 5·7 mm × ap 1·3 mm, S4000 F400, 약 2억 행 · 17.6 GB)을 0.1초 윈도우 특징 캐시로 변환 → 절삭 윈도우 230,856개. "
        "센서 15개(스핀들 전압 제외) × mean/std/rms/p2p와 주파수 특징 91개 계산."),
    bul("네 조건 모두 <b>평탄 → 마모 후 증가</b> 패턴이고 조건마다 힘 크기가 2–3배 다름. exp08은 216p 파일이 없고 243p부터 <b>Fz만 266 → 500 N 급변</b>"
        "(센서 변화는 몇 %, 공구 손상 추정) → 결과를 전체·정상 두 기준으로 평가. 잘린 파일(exp08 243p)은 제외."),

    P("2. 후보 모델 실험 (기본 변수 64개, 같은 조건)", SEC),
    bul(f"Ridge {f('Ridge')} / 정상 {f('Ridge', 'exp08 제외')} N, Linear SVR {f('Linear SVR')} / {f('Linear SVR', 'exp08 제외')} N으로 선형 모델이 안정적. "
        f"<b>TCN</b>(locuslab/TCN, 3.2초 시퀀스)은 정상 {f('TCN', 'exp08 제외')} N으로 좋지만 exp08 급변에서 크게 틀려 전체 {f('TCN')} N."),
    bul(f"잔차 구조(Ridge가 추세, 잔차 모델이 시간 패턴): Ridge + TCN 잔차 정상 {f('Ridge + TCN', 'exp08 제외')} N vs <b>Ridge + LightGBM 잔차 정상 "
        f"{f('Ridge + LightGBM', 'exp08 제외')} N</b>. LightGBM이 TCN보다 정확하고 수 배 빨라 이후 잔차 모델로 채택."),

    P("3. vs. AutoML (같은 변수 · 분할 · 검증 파일, 120초)", SEC),
    bul(f"FLAML {f('FLAML')} N, AutoGluon {f('AutoGluon')} N으로 <b>둘 다 Ridge({f('Ridge')} N)보다 나쁨</b>. 검증 파일은 학습 범위 안(내삽)이라 트리 모델이 선택되지만, "
        "테스트는 범위 밖(외삽)이라 마모 구간을 과소예측. → 라이브러리보다 외삽 가능한 모델 구조가 중요(10·11주차 결론 재현)."),

    P("4. Feature Engineering (선택 · 변환 · 주파수)", SEC),
    bul(f"<b>변환</b>: 센서 × 가공 조건(ae, ap) 상호작용 + 1초 이동평균(D)이 가장 큰 개선 → 정상 {f('[변환] D', 'exp08 제외')} N. "
        f"<b>log 타깃</b>(I)은 마모 후반의 지수적 증가를 따라가 전체 {f('[변환] I')} N(정상은 {f('[변환] I', 'exp08 제외')} N). <b>주파수 특징</b>은 기본 변수에는 정상 조건을 개선({f('[주파수] + 주파수', 'exp08 제외')} N)하나 D에 더하면 오히려 악화({f('[주파수] D + 주파수', 'exp08 제외')} N)."),
    bul(f"<b>선택</b>: Z축 상별 전류는 위치 유지 전류가 회전자 각도에 따라 파일마다 주기적으로 바뀜(힘과 무관) → <b>3상 크기 √(R²+S²+T²)</b>로 교체하자 "
        f"D 정상 {f('[선택·변환] D', 'exp08 제외')} N, I 전체 {f('[선택·변환] I')} N으로 개선. 센서 묶음 SHAP(같은 센서 파생 열의 SHAP 합) 기반 제거에서 "
        f"CV_last 최저 지점 채택 → 제외 센서: {dropped_txt}."),
    bul(f"축별 분해(Fx·Fy·Fz 따로 예측 → √합): exp08 문제는 거의 Fz. 축별 D + LightGBM 잔차(H1) 정상 {f(H1n, 'exp08 제외')} N, 축별 log-Ridge(H0) 전체 {f(H0n)} N."),
]

T = [["모델", "전체 RMSE (R²)", "정상 RMSE (R²)", "exp06", "exp08", "exp12", "exp14"]]
for label, pre in [("Ridge (기본 64)", "Ridge"), ("Linear SVR", "Linear SVR"), ("TCN", "TCN"), ("Ridge + LightGBM 잔차", "Ridge + LightGBM"),
                   ("FLAML", "FLAML"), ("AutoGluon", "AutoGluon"), ("D: 상호작용+이동평균, Z 3상", "[선택·변환] D"),
                   ("I: log 타깃, Z 3상", "[선택·변환] I"), ("H1 축별 D + LightGBM", H1n), ("H0 축별 log-Ridge", H0n), ("★ H2 하이브리드 (최종)", H2n)]:
    r = row(pre)
    T.append([label, f"{r['전체']:.1f} ({r['전체 R²']:.2f})", f"{r['exp08 제외']:.1f} ({r['exp08 제외 R²']:.2f})"]
             + [f"{r[c]:.1f}" for c in ("exp06", "exp08", "exp12", "exp14")])
tb = Table(T, colWidths=[4.6 * cm, 2.6 * cm, 2.6 * cm, 1.45 * cm, 1.45 * cm, 1.45 * cm, 1.45 * cm])
tb.setStyle(TableStyle([
    ("FONT", (0, 0), (-1, -1), "Malgun", 7.9), ("FONT", (0, 0), (-1, 0), "MalgunB", 7.9), ("FONT", (0, -1), (-1, -1), "MalgunB", 7.9),
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3b6f")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#fde9d9")), ("ALIGN", (1, 0), (-1, -1), "CENTER"),
    ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, colors.HexColor("#f2f5fa")]),
    ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b0b8c8")), ("TOPPADDING", (0, 0), (-1, -1), 1.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.2)]))

story += [
    P("5. 최종 모델: H2 하이브리드", SEC),
    bul(f"축마다 <b>D 계열</b>(Ridge + LightGBM 잔차, 정상 구간 담당)과 <b>I 계열</b>(log-Ridge, 마모 가속 구간 담당)을 섞고, 가중치는 사전에 정한 "
        f"<b>외삽 게이트</b> w = clip(누적 Pass ÷ 학습 최대 Pass - 1, 0, 1)로 결정(힘 센서 불필요, 테스트로 튜닝하지 않음) → "
        f"<b>전체 {f(H2n)} N (R² {r2(H2n)}), 정상 {f(H2n, 'exp08 제외')} N (R² {r2(H2n, 'exp08 제외 R²')})</b>. "
        f"기준 Ridge 대비 오차 전체 {(1 - float(f(H2n)) / float(f('Ridge'))) * 100:.0f}%, 정상 {(1 - float(f(H2n, 'exp08 제외')) / float(f('Ridge', 'exp08 제외'))) * 100:.0f}% 감소, "
        f"정상 조건에서도 D 계열 단독(H1 {f(H1n, 'exp08 제외')} N)보다 좋음. 정상 조건 오차는 평균 힘(276 N)의 약 5%."),
    Spacer(1, 2), tb, Spacer(1, 3),
    Image("results/week12_final_pred.png", width=18.2 * cm, height=4.6 * cm),
    P("<b>한계</b>: exp08 Fz 급변은 센서에 거의 드러나지 않아 어떤 모델도 충분히 맞추지 못함. 게이트의 근거(공구를 많이 쓸수록 지수형 모델을 신뢰)는 "
      "물리적 가정이며 다른 공구·조건에서 검증 필요.", S("lim", 7.6, color=colors.HexColor("#444444"))),
]

doc = SimpleDocTemplate("12주차_모델링결과요약_10팀.pdf", pagesize=A4, leftMargin=1.2 * cm, rightMargin=1.2 * cm, topMargin=1.0 * cm, bottomMargin=0.9 * cm,
                        title="12주차 모델링 결과 요약 (10팀)")
doc.build([KeepInFrame(A4[0] - 2.4 * cm, A4[1] - 1.9 * cm, story, mode="shrink")])
print("written 12주차_모델링결과요약_10팀.pdf | selected sensors:", n_sel, sel)
