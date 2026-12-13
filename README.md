# 타이타닉 생존 예측 (Survival Prediction)

타이타닉 승객 데이터로 생존 여부를 예측하는 머신러닝 프로젝트입니다.
4가지 분류 모델을 학습·비교하고, Streamlit 대시보드로 조건별 예측 결과와 모델 성능을 시각화합니다.

## 주요 기능

- **데이터 전처리**: 이름에서 호칭(Title) 추출, 파이프라인으로 결측치 처리(학습 데이터 기준)와 원-핫 인코딩
- **모델 비교**: Logistic Regression, Random Forest, Gradient Boosting, SVM을 홀드아웃·5-fold 교차 검증으로 비교
- **대시보드** (`app.py`)
  - **조건별 생존 결과**: 성별·객실 등급·탑승 항구·호칭 필터에 따라 예측 생존자/사망자 수를 막대 차트로 표시
  - **모델 성능 비교**: 모델별 정확도 표와 차트

## 프로젝트 구조

```
survival-prediction/
├── app.py                  # Streamlit 대시보드
├── predict.py              # 전체 모델 학습 → 예측 → 결과 저장
├── modules/
│   ├── data_loader.py      # 데이터 로드, 제출 파일 저장
│   ├── preprocessing.py    # 전처리
│   └── modeling.py         # 모델 학습·평가
├── datasets/titanic/       # train.csv, test.csv
├── experiments/titanic/    # EDA·모델 비교 노트북
├── outputs/                # 예측 결과(submission*.csv), 모델 정확도(model_results.csv)
├── docs/                   # 정리용 노트북
└── requirements.txt
```

## 설치

Python 3.12 이상이 필요합니다. `requirements.txt`의 버전은 Python 3.14.2 환경 기준입니다.

```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## 사용법

### 1. 모델 학습 및 예측

```bash
python predict.py
```

`train.csv`로 4개 모델을 홀드아웃(8:2)과 5-fold 교차 검증으로 평가하고, 전체 학습 데이터로 다시 학습해 `test.csv`에 대한 예측을 저장합니다.

- `outputs/submission_<모델명>.csv`: 모델별 예측 결과
- `outputs/submission.csv`: 교차 검증 평균 정확도가 가장 높은 모델의 예측 결과 (대시보드에서 사용)
- `outputs/model_results.csv`: 모델별 홀드아웃 정확도, 교차 검증 평균·표준편차

### 2. 대시보드 실행

```bash
streamlit run app.py
```

## 모델 성능

| 모델 | 홀드아웃 정확도 | 5-fold 교차 검증 |
|---|---|---|
| Gradient Boosting | 0.821 | **0.839 ± 0.009** |
| SVM | 0.838 | 0.837 ± 0.017 |
| Logistic Regression | 0.832 | 0.832 ± 0.011 |
| Random Forest | 0.827 | 0.814 ± 0.016 |

- 홀드아웃: 학습 데이터의 20%(179건, `random_state=42`). 1건 차이가 0.56%p라 모델 선택은 교차 검증 평균 기준으로 합니다.
- 기준선: 생존율이 38.4%라 전원 사망으로 예측해도 61.6%입니다.

### 전처리 원칙

- 결측치 대체(Age·Fare 중앙값, Embarked 최빈값)와 인코딩은 scikit-learn `Pipeline` 안에서 **학습 데이터로만 fit**하고, 검증·테스트 데이터에는 같은 값을 적용합니다. (이전에는 test 데이터의 자체 중앙값으로 채워 데이터 누수가 있었습니다.)
- Embarked·Title은 순서가 없는 명목형이라 **원-핫 인코딩**합니다. (이전에는 0~4 숫자로 매핑해 로지스틱 회귀·SVM이 크기 관계로 오해했습니다. 수정 후 두 모델의 홀드아웃 정확도가 0.810→0.832, 0.827→0.838로 올랐습니다.)
- 로지스틱 회귀와 SVM은 `StandardScaler`로 수치형 특성을 표준화합니다.

## 사용 기술

pandas, scikit-learn, Streamlit, Altair, matplotlib
