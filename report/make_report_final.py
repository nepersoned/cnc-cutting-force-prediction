"""최종보고서 생성: python-docx → report/최종보고서_10팀.docx (PDF는 Word로 변환)."""
import os
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "report", "최종보고서_10팀.docx")
FONT = "맑은 고딕"
ACC = RGBColor(0x1F, 0x4E, 0x6B)

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(1.9)
sec.top_margin, sec.bottom_margin = Cm(1.6), Cm(1.5)


def set_font(style, size, bold=False, color=None):
    style.font.name = FONT; style.font.size = Pt(size); style.font.bold = bold
    style.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    if color: style.font.color.rgb = color


st = doc.styles["Normal"]; set_font(st, 9.5)
st.paragraph_format.space_after = Pt(2); st.paragraph_format.line_spacing = 1.12
for name, size in (("Heading 1", 12.5), ("Heading 2", 10.5)):
    h = doc.styles[name]; set_font(h, size, True, ACC)
    h.paragraph_format.space_before = Pt(8 if name == "Heading 1" else 4); h.paragraph_format.space_after = Pt(2)
    h.paragraph_format.keep_with_next = True


def para(text, bold_prefix=None, size=None, align=None, after=None):
    p = doc.add_paragraph()
    if bold_prefix:
        r = p.add_run(bold_prefix); r.bold = True
    r = p.add_run(text)
    if size: r.font.size = Pt(size)
    if align is not None: p.alignment = align
    if after is not None: p.paragraph_format.space_after = Pt(after)
    return p


def bullet(text, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(1); p.paragraph_format.left_indent = Cm(0.5)
    if bold_prefix:
        r = p.add_run(bold_prefix); r.bold = True
    p.add_run(text); return p


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr(); s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), hexcolor); tcPr.append(s)


def table(rows, widths, caption, bold_rows=(), align_first_left=True, size=8.5):
    cap = doc.add_paragraph(); r = cap.add_run(caption); r.bold = True; r.font.size = Pt(8.5)
    cap.paragraph_format.space_before = Pt(4); cap.paragraph_format.space_after = Pt(1); cap.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j); c.width = Cm(widths[j]); c.text = ""
            p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.keep_with_next = i < len(rows) - 1          # keep the whole table on one page
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (j == 0 and align_first_left) else WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(v)); run.font.size = Pt(size)
            if i == 0 or i in bold_rows: run.bold = True
            if i == 0: shade(c, "DCE6EE")
            elif i in bold_rows: shade(c, "F6EBDD")
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


# ---------------------------------------------------------------- 제목
p = para("CNC 밀링 센서 신호 기반 절삭력 예측", size=16, align=WD_ALIGN_PARAGRAPH.CENTER, after=0); p.runs[0].bold = True
para("빅데이터 모델링 최종보고서 · 10팀 (배진형, 한지원, 서윤국)", size=10, align=WD_ALIGN_PARAGRAPH.CENTER, after=6)

# ---------------------------------------------------------------- 1. 서론
doc.add_heading("1. 서론", 1)
doc.add_heading("1.1 연구 배경 및 목적", 2)
para("절삭력은 공구 마모·파손과 가공 품질을 판단하는 핵심 신호지만, 공구 동력계(dynamometer)는 비싸고 실제 생산 설비에 "
     "상시 부착하기 어렵다. 본 연구는 CNC 밀링 가공 중 상시 수집 가능한 스핀들·이송축 전류, 가속도, 음향 신호만으로 "
     "동력계가 측정한 3축 절삭력(Fx, Fy, Fz)을 예측하는 모델을 만드는 것을 목적으로 한다.")
doc.add_heading("1.2 문제 정의 및 연구 방향", 2)
bullet("0.1초(640샘플) 구간마다 합력 RMS  Fres = √(Fx²+Fy²+Fz²) 를 예측하는 회귀 문제. "
       "조건마다 앞 70% 파일로 학습하고 뒤 30%로 평가하므로, 테스트는 공구가 더 마모된 학습 범위 밖 구간이다.", "수업 과제: ")
bullet("학습에 없던 절삭 폭 ae = 3 mm 조건(exp15, exp18)에서 샘플(6,400 Hz)마다의 순간 힘 √((Fx²+Fy²+Fz²)/3) 를 예측, "
       "지표는 MAPE.", "Kaggle 대회: ")
para("두 문제 모두 핵심은 외삽이다(마모에 따른 힘 증가, 처음 보는 절삭 조건). 따라서 학습 범위 밖으로 값을 늘릴 수 있는 "
     "선형 모델과 절삭 역학(물리) 지식을 중심에 두고, 트리·AutoML·딥러닝 모델은 같은 분할에서 비교 대상으로 사용했다.")

# ---------------------------------------------------------------- 2. 전처리 / FE
doc.add_heading("2. 데이터 전처리 및 Feature Engineering", 1)
doc.add_heading("2.1 데이터 특성 및 전처리", 2)
para("S4000 rpm, F400 조건에서 ae ∈ {5, 7} mm × ap ∈ {1, 3} mm 의 네 실험(exp06·08·12·14, 파일 60개)이며, "
     "6,400 Hz로 센서 15채널(스핀들 전류·전압 3상, X·Y·Z축 전류 3상, 가속도 2, 음향 1)과 힘 3채널을 기록했다. "
     "스핀들 전압은 입력에서 제외했고, 108초에서 잘린 exp08 243p 파일도 제외했다. 640샘플 구간마다 채널별 mean·std·rms·p2p 를 계산하고 "
     "ae, ap, 누적 Pass(공구 사용량), 파일 내 시간을 더해 기준 변수 64개를 만들었다. "
     "주의할 점은 exp08 후반(243p 이후)에 Fz가 266 → 500 N으로 급변하지만 센서에는 거의 드러나지 않는다는 것이다(공구 손상 추정).")
doc.add_heading("2.2 가공/비가공 구간 구분", 2)
bullet("조건마다 log(1+Fres_std)에 K-means(k=2)를 적용해 힘 변동이 큰 군집을 절삭으로 정하고, "
       "파일 안에서 5구간 이동 다수결로 경계를 다듬었다. 학습·평가 모두 절삭 구간만 사용했다(비절삭은 예측 목적이 아님).",
       "수업 과제(힘 정보 사용 가능): ")
bullet("테스트에는 힘이 없으므로 예측한 구간 수준이 파일 내 하위 30%보다 큰 구간을 절삭으로 판정하고, "
       "절삭 구간에만 회전 파형을 곱하며 절삭/비절삭에 서로 다른 보정 배수를 적용했다(5.1절).", "Kaggle(전 구간 예측): ")
doc.add_heading("2.3 주파수 변환 기반 Feature Engineering", 2)
bullet("Hann 창 FFT(분해능 10 Hz)로 7채널(가속도 2, 음향, 전류 4)마다 날 통과 주파수(2날×4000 rpm = 133.3 Hz)의 "
       "1–4배 고조파 파워, 5개 대역 파워(0–3,200 Hz), 스펙트럼 중심, 첨도·왜도·파고율 등 91개를 추가했다.", "구간 스펙트럼 변수: ")
bullet("가속도 1의 58–75 Hz 대역(회전 주파수 66.7 Hz) Hilbert 변환으로 순간 위상을 구하고, 0.5초마다 직선으로 맞춰 "
       "공구 회전각을 추정했다. 이 위상으로 절삭 역학 파형을 계산한다(3.1절).", "회전 위상(Kaggle): ")
bullet("조건 상호작용(센서×ae, ×ap), 1초 이동평균, log 변환(log 타깃 + log ae·ap), 이동평균×조건.", "기타 변환: ")

# ---------------------------------------------------------------- 3. 방법론
doc.add_heading("3. 연구 방법론", 1)
doc.add_heading("3.1 모델링 프레임워크 및 활용 모델", 2)
bullet("Ridge, Linear SVR(scikit-learn), LightGBM, TCN(PyTorch), AutoML 2종(AutoGluon, FLAML), 해석은 SHAP.", "사용 모델: ")
bullet("① D 계열 = 축별 Ridge(변수 340개) + LightGBM 잔차, ② I 계열 = 축별 log 타깃 Ridge(변수 230개). "
       "외삽 게이트 w = clip(누적 Pass ÷ 학습 최대 누적 Pass − 1, 0, 1) 로 예측 = (1−w)·D + w·I. "
       "학습 범위 끝(1.0배)에서는 D, 두 배(2.0배)에서는 I만 쓴다. 게이트는 힘 센서 없이 계산되며 사전에 정한 규칙이다. "
       "축별 예측을 √(Fx²+Fy²+Fz²) 로 합친다.", "최종 모델 H2 하이브리드: ")
bullet("예측 = 구간 수준 × 회전 파형^0.5 × 보정 배수. 구간 수준은 MAPE를 최소화하는 1/y 가중 중앙값을 log-Ridge로 예측하고, "
       "회전 파형은 2날 하향 절삭 역학식 F(θ) ∝ (sin θ)^m + b (맞물림 각 arccos(1−2·ae/D) 안, 두 번째 날 비율 r)에 "
       "추정 위상을 넣어 만든다. 파라미터(D=15.6 mm, m=1.01, r=0.24)는 ae 5·7 데이터에 함께 맞췄다.", "Kaggle 모델: ")
doc.add_heading("3.2 학습 및 검증 데이터 구성", 2)
para("조건마다 누적 Pass 순서로 앞 70% 파일 학습, 뒤 30% 파일 테스트(파일 단위 분할로 같은 가공이 양쪽에 섞이지 않음). "
     "하이퍼파라미터와 앙상블 가중치는 각 조건의 마지막 학습 파일을 검증으로 쓰는 CV_last 로 골랐다. "
     "11주차 실험에서 시간순 k-fold 평균은 테스트 순위와 맞지 않았고(Spearman −0.21–0.74), 마모가 시작되는 마지막 fold는 "
     "잘 맞았기(0.72–0.97) 때문이다. Kaggle에서는 테스트 조건이 새로운 ae이므로 ae 7로 학습 → ae 5 평가와 그 반대의 "
     "양방향 교차 검증을 썼다(한 방향만 보고 고른 v1은 공개 점수 0.798로 무너졌다).")
doc.add_heading("3.3 실험 설계 및 평가지표", 2)
para("① 기준 모델 비교 → ② 변수 공학(한 가지씩, 이후 조합) → ③ 잔차 모델 → ④ 앙상블·게이트 → ⑤ 축별 분리 → ⑥ 센서 선별(SHAP) "
     "순서로, 각 단계에서 CV_last로 고른 설정만 다음 단계로 넘겼다. 테스트 점수를 보고 정한 설정은 결과에서 제외했다. "
     "지표는 테스트 RMSE [N]과 R²(전체 4조건, 급변이 있는 exp08을 뺀 정상 3조건)이고, Kaggle은 샘플 단위 MAPE이다.")

# ---------------------------------------------------------------- 4. 결과
doc.add_heading("4. 모델 실험 결과", 1)
doc.add_heading("4.1 모델별 성능 비교 (AutoML·오픈소스 모델 포함)", 2)
table([["모델 (기준 변수 64개)", "전체 RMSE (R²)", "정상 3조건", "exp08"],
       ["평균 예측", "177.5", "–", "335.1"],
       ["Linear SVR (C=0.1)", "92.2 (0.61)", "41.9 (0.73)", "–"],
       ["Ridge", "93.5 (0.60)", "38.9 (0.77)", "182.0"],
       ["TCN (PyTorch)", "113.2", "28.6 (0.88)", "230.7"],
       ["FLAML (트리, 120초)", "114.4", "–", "226.3"],
       ["AutoGluon (120초)", "120.0", "–", "235.3"]],
      [5.6, 3.6, 3.4, 2.6], "표 1. 기준 모델 비교 (테스트 RMSE [N])", bold_rows=(2, 3))
para("선형 모델(Ridge, Linear SVR)이 가장 좋았다. 트리 기반 AutoML은 학습 범위 밖으로 값을 늘리지 못해 마모로 커진 힘을 "
     "과소예측했고, TCN은 정상 조건에서는 좋지만 exp08 급변에서 크게 틀렸다. 이후 실험은 Ridge를 중심으로 진행했다.")
table([["Ridge 변수 조합", "변수 수", "CV_last", "전체", "정상 3조건", "exp08"],
       ["A 기준", "64", "27.2", "93.5", "38.9", "181.8"],
       ["B 조건 상호작용", "184", "14.1", "85.6", "18.4", "175.7"],
       ["C B + 1초 이동평균", "244", "12.6", "82.7", "18.4", "169.5"],
       ["D C + 이동평균×조건", "364", "13.4", "84.6", "17.1 (0.955)", "173.9"],
       ["I log 타깃 + C", "246", "20.0", "64.4 (0.81)", "34.5", "118.9"]],
      [5.0, 1.6, 1.8, 2.3, 2.6, 1.8], "표 2. 변수 공학 (Ridge, 테스트 RMSE [N])", bold_rows=(4, 5))
para("조건 상호작용과 1초 이동평균으로 정상 조건 오차가 38.9 → 17.1 N으로 줄었다(D). 반면 log 타깃 모델(I)은 마모 후반의 "
     "지수적 증가를 따라가 전체 오차를 64.4 N까지 낮췄다. 두 모델이 잘하는 구간이 정반대였고, 고정 가중 앙상블은 "
     "필요한 가중치가 구간마다 반대라 둘 다 잡지 못했다(CV_last 가중 0.89:0.11 → 전체 84.3 N). 이것이 외삽 게이트를 도입한 이유다.")
table([["최종 후보 (축별, 센서 14개)", "CV_last", "전체 RMSE (R²)", "정상 3조건 (R²)", "exp08"],
       ["H0  I 계열만", "17.10", "59.5 (0.839)", "29.7 (0.865)", "111.7"],
       ["H1  D 계열만 (+LightGBM 잔차)", "10.03", "85.2 (0.670)", "15.8 (0.962)", "175.8"],
       ["H2  외삽 게이트 1.0→2.0 (최종)", "10.03", "65.9 (0.803)", "16.9 (0.956)", "134.2"],
       ["H6  축마다 CV_last 고정 가중", "9.65", "82.8 (0.688)", "15.8 (0.962)", "170.6"]],
      [5.6, 1.8, 3.0, 3.0, 1.8], "표 3. 하이브리드 후보 비교", bold_rows=(3,))
para("H2는 정상 조건에서 최저(15.8 N)보다 1.1 N만 손해 보면서 전체 오차를 85.2 → 65.9 N으로 줄인 가장 균형 잡힌 모델이다. "
     "정상 조건 평균 힘 276 N 대비 오차율은 약 6%이다. 남은 오차의 대부분은 exp08 Fz 급변 구간이다(그림 1).")
pic = doc.add_paragraph(); pic.alignment = WD_ALIGN_PARAGRAPH.CENTER; pic.paragraph_format.space_after = Pt(0)
pic.add_run().add_picture(os.path.join(ROOT, "results", "week12_final_pred.png"), width=Cm(17.0))
c = para("그림 1. 테스트 파일별 Fres 중앙값: 실제(검정), D 계열(파랑), I 계열(주황), 최종 H2(빨강)", size=8, align=WD_ALIGN_PARAGRAPH.CENTER)
para("SHAP(같은 센서의 파생 변수 기여를 합산) 결과 가속도 1과 Z축 전류 3상이 핵심이었고, 음향은 기여가 0.009로 가장 작았다. "
     "음향을 빼자 CV_last(17.74 → 17.10)와 테스트(60.9 → 59.5 N)가 함께 좋아져 최종 센서를 14개로 정했다.")

doc.add_heading("4.2 주요 하이퍼파라미터에 따른 성능 비교", 2)
table([["I 계열 Ridge alpha", "CV_last", "전체", "정상 3조건", "exp08"],
       ["CV_last 선택 (Fx·Fz 0.001, Fy 1000)", "17.7", "60.9", "29.9", "114.8"],
       ["1 / 10 / 100 (전 축 동일)", "21.4 / 21.5 / 20.6", "65.7 / 66.5 / 66.6", "49.6 / 49.9 / 44.0", "102.7 / 104.4 / 113.3"],
       ["1,000", "18.6", "63.6", "28.8", "121.9"],
       ["10,000", "22.8", "76.3", "24.5", "153.0"]],
      [5.2, 2.8, 3.0, 3.0, 3.2], "표 4. 정규화 강도에 따른 성능 (테스트 RMSE [N])", bold_rows=(1,), size=8)
para("정규화가 강할수록 정상 조건은 좋아지지만 급변 추종력이 떨어진다(alpha 10,000에서 exp08 153 N). 잔차 LightGBM은 "
     "lr 0.03, leaves 31, min_data 200에 CV_last 조기 종료를 썼다. 같은 기준 모델 위에서 LightGBM 잔차가 TCN 잔차보다 "
     "정확하고(정상 3조건 24.2 vs 27.4 N) 8배 빨라 TCN은 폐기했다. AutoML은 타깃당 120초(11주차 180초) 예산으로 탐색했다.")
doc.add_heading("4.3 Fine-tuning", 2)
para("사전학습 모델을 가져와 미세조정하는 방식은 쓰지 않았다. TCN은 처음부터 학습했고, AutoML은 라이브러리 기본 탐색 공간을 사용했다.")
doc.add_heading("4.4 Kaggle 대회 결과", 2)
table([["제출", "내용", "공개 MAPE"],
       ["v1", "구간 log-Ridge, 7→5 한 방향 검증", "0.798"],
       ["v2", "구간 log-Ridge, 양방향 검증, 배수 0.7", "0.475"],
       ["v3", "× 물리 파형, 배수 1.1 하나", "0.555"],
       ["G (최고)", "× 파형^0.5, 절삭 1.0 / 비절삭 0.7", "0.462"]],
      [2.4, 9.0, 3.0], "표 5. Kaggle 공개 점수 (낮을수록 좋음)", bold_rows=(4,))
para("정답을 원본 힘으로 역산한 결과, 정답은 0.1초 평균이 아니라 샘플마다의 순간 힘이었다. 절삭 중 순간 힘의 1회전(96샘플) 뒤 "
     "자기상관이 1.00이어서 구간 안의 출렁임은 공구 회전에 묶인 반복 파형임을 확인했다. 데이터로 배운 파형(LightGBM)은 "
     "다른 ae로 옮기면 무너져서 물리식 파형을 썼다. 공개 점수(exp15만 반영)는 0.462였지만 최종 비공개 점수(exp18)는 "
     "0.621로 14팀 중 9위였다. 공개 점수를 보며 조정한 보정 배수가 ap가 다른 exp18로 옮겨지지 않은 것이 주된 원인이다.")

# ---------------------------------------------------------------- 5. Ablation
doc.add_heading("5. Ablation Study", 1)
doc.add_heading("5.1 가공/비가공 구간 구분 적용에 따른 성능 비교", 2)
table([["Kaggle 제출 (같은 수준 모델)", "가공/비가공 구분", "공개 MAPE"],
       ["수준만 (v2)", "없음", "0.475"],
       ["파형^1.0, 전 구간 배수 0.85 (B)", "없음 (단일 배수)", "0.545"],
       ["파형^1.0, 절삭 1.5 / 비절삭 0.7 (E)", "있음", "0.464"],
       ["파형^0.5, 전 구간 배수 0.85 (C)", "없음 (단일 배수)", "0.489"],
       ["파형^0.5, 절삭 1.0 / 비절삭 0.7 (G)", "있음", "0.462"]],
      [7.8, 3.6, 2.8], "표 6. 절삭 구간 구분의 효과 (파형은 절삭 판정 구간에만 적용)", bold_rows=(3, 5))
para("같은 파형이라도 절삭/비절삭을 구분해 배수를 따로 주면 0.545 → 0.464, 0.489 → 0.462로 크게 좋아졌다. 수준 모델은 가중 "
     "중앙값(평균보다 낮은 값)을 예측하는데 파형은 구간 평균이 1이 되게 만든 모양이라, 절삭 구간에만 더 큰 배수가 필요하기 "
     "때문이다. 구분 없이 파형을 곱하면 수준만 쓴 v2보다 오히려 나빠졌다. 수업 과제에서는 비절삭 구간을 예측 대상에서 "
     "제외하는 것으로 설계했기 때문에(2.2절) 별도의 전후 비교는 하지 않았다. 한편 센서만으로 절삭 여부를 맞히는 분류 모델은 "
     "정확도가 59–83%에 그쳐, 예측 수준 분위수로 판정하는 방식을 썼다.")
doc.add_heading("5.2 주파수 변환 기반 Feature Engineering 적용에 따른 성능 비교", 2)
table([["Ridge 변수", "주파수 변수", "CV_last", "전체", "정상 3조건"],
       ["기준 64개", "없음 → 추가 (F1, 155개)", "27.2 → 18.0", "93.5 → 97.2", "–"],
       ["+ log 변환", "없음 → 추가 (F3, 155개)", "31.7 → 19.7", "85.7 → 97.2", "–"],
       ["+ 조건 상호작용", "없음 → 추가 (F2, 275개)", "14.2 → 13.0", "85.6 → 90.7", "–"],
       ["C (상호작용 + 이동평균)", "없음 → 추가 (G, 335개)", "12.6 → 12.4", "82.7 → 90.9", "18.4 → 21.2"]],
      [4.4, 4.6, 2.6, 2.8, 2.6], "표 7. 구간 스펙트럼 변수 추가 전후 (테스트 RMSE [N])", size=8)
para("스펙트럼 변수는 CV_last는 낮추지만 테스트(외삽 구간)는 모든 조합에서 나빠졌다. 고조파·대역 파워가 학습 구간의 공구 "
     "상태에 과적합되어 마모가 진행된 구간으로 옮겨지지 않은 것으로 본다. 그래서 최종 모델에서는 제외했다. 반대로 Kaggle에서 "
     "주파수 영역으로 구한 회전 위상(Hilbert 변환)으로 만든 물리 파형은 공개 점수를 0.475 → 0.462로 개선했다. "
     "주파수 정보는 통계 변수로 넣기보다 물리 구조(회전각)로 쓸 때 다른 조건으로 잘 옮겨졌다.")

# ---------------------------------------------------------------- 6. 결론
doc.add_heading("6. 결론", 1)
doc.add_heading("6.1 주요 결과 및 시사점", 2)
bullet("테스트가 마모·조건 면에서 학습 범위 밖에 있다는 것이 가장 큰 어려움이었고, 외삽이 가능한 선형 모델이 트리·AutoML보다 "
       "일관되게 좋았다(Ridge 93.5 N vs AutoGluon 120.0 N).")
bullet("정상 구간(D 계열)과 급변 구간(log 타깃 I 계열)의 강점이 정반대여서, 공구 사용량만으로 계산하는 사전 규칙 게이트로 "
       "둘을 섞은 H2가 전체 65.9 N(R² 0.80), 정상 조건 16.9 N(R² 0.956)을 얻었다.")
bullet("CV 평균이 아니라 마모가 시작되는 마지막 학습 파일(CV_last)로 고른 설정이 테스트 순위와 맞았다. 외삽 문제에서는 검증 "
       "구간을 테스트와 비슷한 상황으로 잡는 것이 모델 선택만큼 중요했다.")
bullet("Kaggle에서는 정답 정의 역산과 물리식(회전 파형)이 데이터 기반 파형보다 새로운 조건으로 잘 옮겨졌다.")
doc.add_heading("6.2 한계점 및 향후 개선 방향", 2)
bullet("exp08 후반의 Fz 급변(공구 손상 추정)은 센서에 거의 드러나지 않아 어떤 모델도 110 N 아래로 맞추지 못했다. "
       "손상 감지용 고주파 이벤트 변수나 별도 이상 탐지 모델이 필요하다.")
bullet("외삽 게이트(1.0→2.0배)는 물리적 가정에 기반한 규칙이며 다른 조건에서 검증되지 않았다.")
bullet("Kaggle에서는 공개 점수에 맞춘 보정 배수가 비공개(exp18)로 옮겨지지 않았다(0.462 → 0.621). 마감 직전 물리 파형 위에 "
       "1D CNN으로 샘플별 잔차를 학습하는 방법도 시도했으나, 양방향 교차 검증에서 4개 경우 모두 물리 파형보다 나빠 제출하지 않았다. "
       "향후에는 배수를 교차 검증으로만 정하고, 시점별 시퀀스 모델과 물리 파형을 결합하는 방향을 검증할 계획이다.")
para("전체 코드: GitHub 저장소(별도 제출). 수업 과제 week10–12 노트북·스크립트, Kaggle 커널(kaggle/), 13주차 스크립트(week13_kaggle/scripts/).",
     size=8.5)

doc.save(OUT); print("saved", OUT)
