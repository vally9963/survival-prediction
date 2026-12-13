# 타이타닉 생존 예측 (Survival Prediction)

타이타닉 승객 데이터로 생존 여부를 예측하는 머신러닝 프로젝트입니다.
4가지 분류 모델을 학습·비교하고, Streamlit 대시보드로 조건별 예측 결과와 모델 성능을 시각화합니다.

## 주요 기능

- **데이터 전처리**: 결측치 처리(Age·Fare 중앙값, Embarked 최빈값), 이름에서 호칭(Title) 추출, 범주형 변수 인코딩
- **모델 비교**: Logistic Regression, Random Forest, Gradient Boosting, SVM 학습 및 검증 정확도 비교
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
├── outputs/                # 예측 결과(submission_*.csv), 모델 정확도(model_results.csv)
├── docs/                   # 정리용 노트북
└── requirements.txt
```

## 설치

Python 3.10 이상을 권장합니다.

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

`train.csv`를 8:2로 나눠 4개 모델을 학습·평가하고, `test.csv`에 대한 예측을 저장합니다.

- `outputs/submission_<모델명>.csv`: 모델별 예측 결과
- `outputs/model_results.csv`: 모델별 검증 정확도

### 2. 대시보드 실행

```bash
streamlit run app.py
```

> 대시보드의 "조건별 생존 결과" 탭은 `outputs/submission.csv`를 읽습니다.
> `predict.py`는 이 파일을 직접 만들지 않으므로, 사용할 모델의 결과를 복사해 두세요.
> 예: `outputs/submission_random_forest.csv` → `outputs/submission.csv`

## 모델 성능

검증 세트(학습 데이터의 20%, `random_state=42`) 기준 정확도:

| 모델 | 정확도 |
|---|---|
| Random Forest | 0.832 |
| Logistic Regression | 0.810 |
| Gradient Boosting | 0.799 |
| SVM | 0.654 |

SVM은 피처 스케일링 없이 학습해 성능이 낮게 나옵니다.

## 사용 기술

pandas, scikit-learn, Streamlit, Altair, matplotlib
