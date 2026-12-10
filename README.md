# CNC 절삭력 예측

CNC 밀링 가공 중 수집한 센서 신호(스핀들·이송축 전류, 스핀들 전압, 가속도, 음향)로 **3축 절삭력 Fx, Fy, Fz**를 예측합니다.

## 파일

| 파일 | 내용 |
|---|---|
| `week10_CNC_cutting_force_완성.ipynb` | 10주차 제출본. 실행 결과(표·그래프 12개)와 해석 포함 |
| `week10_CNC_cutting_force.ipynb` | 같은 노트북의 출력 없는 버전. Colab에서 처음부터 돌릴 때 사용 |
| `CNC_절삭력_예측_데이터셋_개요.pdf` | 데이터셋 설명 |
| `week11_linear_hybrid_comparison_완성.ipynb` | 11주차: 선형 모델·하이브리드 모델 비교 (실행 결과 포함) |
| `week11_linear_hybrid_comparison.ipynb` | 같은 노트북의 출력 없는 버전. 10주차의 `cache/*_win640.parquet`가 필요 |
| `week11b_target_feature_sets_완성.ipynb` | 11주차 (2): 타깃별 feature 구성 실험 (실행 결과 포함). 출력 없는 버전은 `_완성` 없는 파일 |
| `week11c_automl_autogluon_flaml_완성.ipynb` | 11주차 (3): AutoGluon · FLAML 성능 비교 (실행 결과 포함). 출력 없는 버전은 `_완성` 없는 파일 |
| `doc/선형모델_선행연구_조사.md` | 선형 모델 선택을 위한 선행 연구 조사 |

## 10주차 내용

1. **EDA**: 파일 구조, 원신호, 주파수 분석(날 통과 주파수 132.8 Hz → 2날 공구), 절삭/비절삭 구간, 공구 사용량에 따른 절삭력 변화, 영점 드리프트, 상관관계
2. **Target 정의**: 0.1초(640샘플) 윈도우의 **RMS 힘 `Fx_rms`, `Fy_rms`, `Fz_rms`**. 절삭 구간만 사용하고, 같은 시점의 힘 신호와 **스핀들 전압**은 입력에서 제외
3. **평가지표**: 주 지표 RMSE [N], 보조 MAE·R²·NRMSE. 공구 사용량 순서로 파일 단위 분할(학습 19~190 Pass / 테스트 209~247 Pass)
4. **베이스라인**: 평균 예측, Ridge, RandomForest
5. **AutoML(FLAML)**: LightGBM·XGBoost·RandomForest·ExtraTrees 탐색, 파일 단위 Group K-Fold

### 주요 결과 (테스트 세트, RMSE [N] (R²))

| 타깃 | 평균 예측 | Ridge | RandomForest | AutoML |
|---|---|---|---|---|
| Fx_rms | 55.2 | **12.1 (0.91)** | 40.8 (0.00) | 42.2 (-0.07) |
| Fy_rms | 18.3 | **4.2 (0.92)** | 20.7 (-0.90) | 19.2 (-0.64) |
| Fz_rms | 22.8 | **7.4 (0.89)** | 8.9 (0.85) | 9.3 (0.83) |

테스트 구간은 공구 사용량이 늘면서 학습 때보다 큰 절삭력이 나오는 구간입니다. RandomForest와 AutoML 같은 트리 모델은 학습 범위 밖으로 외삽하지 못해 과소예측했고, 선형 모델(Ridge)이 세 축 모두에서 가장 좋았습니다. 자세한 해석과 다음 단계는 노트북 4-4절에 있습니다.

## 11주차 내용: 선형 모델 · 하이브리드 모델 비교

선행조사(`doc/선형모델_선행연구_조사.md`)의 추천 모델과 하이브리드를 같은 분할에서 비교했습니다. 하이퍼파라미터는 학습 파일 안의 시간순 expanding window CV(파일 1~k 학습 → k+1 검증)로 골랐습니다.

| 모델 [feature] | Fx_rms | Fy_rms | Fz_rms | 평균 R² |
|---|---|---|---|---|
| **Ridge [센서+누적 Pass·시간]** | **12.1** | **4.2** | **7.4** | **0.91** |
| Ridge [물리 feature + lag 1] | 20.0 | 4.9 | 9.1 | 0.83 |
| Ridge + RandomForest 잔차 | 23.0 | 4.8 | 9.5 | 0.80 |
| Ridge + LightGBM 잔차 [물리 feature] | 28.1 | 6.7 | 7.6 | 0.74 |
| ElasticNet / PLS [물리 feature] | 20.7 / 19.0 | 5.9 / 6.3 | 14.7 / 16.4 | 0.73 / 0.70 |
| LightGBM linear_tree [물리 feature] | 31.3 | 7.5 | 9.0 | 0.67 |
| RandomForest | 40.8 | 20.7 | 8.9 | -0.02 |

- 최종 모델은 Ridge입니다. 하이브리드는 트리 단독보다 크게 낫지만, 잔차 트리가 마모 구간에서 다시 과소예측해 Ridge를 넘지 못했습니다.
- 학습 구간 대부분(114~171 Pass)은 절삭력이 일정해서 CV 평균은 외삽 성능을 반영하지 못했습니다. 마모가 시작되는 마지막 fold(190 Pass)의 점수가 테스트 순위와 일치했습니다.

### 타깃별 feature 구성 (Ridge)

| 구성 | Fx_rms | Fy_rms | Fz_rms | 평균 R² |
|---|---|---|---|---|
| 공통: 센서 + 누적 Pass·시간 | 12.8 | 4.4 | 7.5 | 0.902 |
| **타깃별**: Fx 주축 전류 제외 / Fy 3상 합치기 + lag 1 / Fz 음향 제외 | **9.1** | **4.4** | **7.4** | **0.919** |

- 타깃별 구성은 마모가 시작되는 190 Pass fold의 점수로 골랐습니다. 이 점수는 테스트 순위와 잘 맞았습니다(Spearman 0.72~0.97). CV 평균은 맞지 않았습니다(-0.21~0.74).
- Fx는 주축 전류를 빼면 과소예측이 줄어듭니다(bias -9.5 → -2.9 N). 다만 선택 점수 차이는 2%로 작아서 추가 확인이 필요합니다.
- 가속도는 모든 축에 필수이고, 음향과 Y축 전류는 기여가 없습니다. 선행조사의 축 매핑 가설(Fx = 주축 + X축 전류 등)은 성능이 나빠 기각했습니다.

### AutoML 라이브러리 비교: AutoGluon vs FLAML

같은 feature(센서 + 누적 Pass·시간), 같은 분할, 같은 내부 fold(학습 파일을 시간순 블록 4개로), 타깃당 180초로 비교했습니다. 탐색 지표는 RMSE입니다.

| 설정 | Fx_rms | Fy_rms | Fz_rms | 평균 R² |
|---|---|---|---|---|
| **Ridge (기준)** | **12.1** | **4.2** | **7.4** | **0.909** |
| FLAML (+선형: ElasticNet·LassoLars) | 12.2 | 16.1 | 13.1 | 0.475 |
| AutoGluon (+선형: LR) | 33.6 | 14.5 | 13.3 | 0.349 |
| FLAML (트리) | 38.0 | 16.1 | 14.0 | 0.201 |
| AutoGluon (`best_quality`) | 42.9 | 17.6 | 12.4 | 0.078 |

- 어떤 AutoML 설정도 Ridge를 넘지 못했습니다. 같은 조건에서는 FLAML이 AutoGluon보다 낫습니다.
- AutoGluon은 bagging·stacking으로 CV RMSE가 가장 낮았지만 테스트에서는 가장 나빴습니다. 시간 예산 180초를 넘겨 222~294초를 썼고, 학습한 모델은 4~8개였습니다.
- 선형 후보를 넣으면 FLAML이 Fx에서 LassoLars를 골라 Ridge 수준이 됩니다. Fy·Fz에서는 CV가 다시 LightGBM을 골랐지만, 테스트에서는 LassoLars가 훨씬 좋았습니다(Fy 4.7 vs 16.1 N). CV 평균이 외삽 성능을 반영하지 못한다는 위 결론과 같습니다.
- 로컬(PyTorch 없음)에서 실행해 AutoGluon의 신경망 모델은 후보에서 빠졌습니다. Colab에서 다시 실행하면 AutoGluon 결과가 달라질 수 있습니다.

## 브랜치

- `main`: 10주차 제출본 (평균 힘 타깃)
- `JWH`: RMS 타깃 · 스핀들 전압 제외 · RandomForest 베이스라인 · 11주차 선형/하이브리드 비교 · 타깃별 feature 구성 · AutoGluon/FLAML 비교

## 실행 방법 (Colab)

1. 데이터 `20230804_S4000_F400_ae7000u_ap3000u_6400Hz_merged.parquet`(3.4GB, 저장소에 미포함)를 Google Drive에 올립니다.
2. Colab에서 `week10_CNC_cutting_force.ipynb`를 열고 **런타임 → 모두 실행**을 누릅니다.
   - 데이터 셀의 `DATA_PATH`를 비워 두면 내 드라이브 전체에서 `*_merged.parquet`를 자동으로 찾습니다.
   - 특징 추출 결과는 Drive의 `cache/`에 저장되어 다시 실행할 때 바로 불러옵니다.
3. 전체 실행에 20~25분 정도 걸립니다(AutoML 타깃당 3분).

## 최종보고서 (14주차)

- `report/최종보고서_10팀.pdf`: 최종보고서 (5쪽). `report/make_report_final.py`로 생성하고 `report/topdf.ps1`(Word)로 PDF 변환
- 보고서 내용별 코드 위치
  - 전처리·윈도우 특징·주파수 특징: `build_cache.py`, `cnc_common.py`(K-means 절삭 구간 판별), `build_derived.py`
  - 기준 모델·AutoML·TCN: `exp_baseline.py`, `exp_svr_gate.py`, `exp_tcn.py`, `week11c_automl_autogluon_flaml_완성.ipynb`
  - 변수 공학·잔차·앙상블·게이트·축별·SHAP·최종 H2: `exp_features.py`, `exp_ridge2.py`, `exp_residual.py`, `exp_ensemble2.py`, `exp_gate*.py`, `exp_axes.py`, `exp_one.py`, `exp_shap_*.py`, `exp_hybrid.py`, `week12_CNC_final_modeling_완성.ipynb`
  - Kaggle: `week13_kaggle/scripts/`(수준 모델 `model_v*.py`, 물리 파형, 제출 `v3_variants*.py`·`multi_sub.py`), `kaggle/*/`(Kaggle 커널: `phys_sub` 최종 파형 제출, `resid`·`resid_cpu` 1D CNN 잔차 시도)
