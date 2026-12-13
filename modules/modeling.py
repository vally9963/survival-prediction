# modeling.py
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
import pandas as pd

from modules.data_loader import save_submission

NUM_COLS = ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare']  # Pclass는 1<2<3 순서가 의미 있어 수치형으로 둠
CAT_COLS = ['Embarked', 'Title']                         # 순서가 없는 명목형 → 원-핫 인코딩
BIN_COLS = ['Sex']


def build_preprocessor(scale):
    """
    결측치 대체 + 인코딩 단계.
    파이프라인 안에 넣어 두면 fit할 때 '학습 데이터'의 중앙값·최빈값만 계산하고,
    검증·테스트 데이터에는 그 값을 그대로 적용한다.
    scale=True: 거리·계수 기반 모델(로지스틱, SVM)용 표준화
    """
    num_steps = [SimpleImputer(strategy='median')]
    if scale:
        num_steps.append(StandardScaler())

    return ColumnTransformer([
        ('num', make_pipeline(*num_steps), NUM_COLS),
        ('cat', make_pipeline(SimpleImputer(strategy='most_frequent'),
                              OneHotEncoder(handle_unknown='ignore')), CAT_COLS),
        ('bin', 'passthrough', BIN_COLS),
    ])


def get_models():
    return {
        'logistic': make_pipeline(build_preprocessor(scale=True), LogisticRegression(max_iter=1000)),
        'random_forest': make_pipeline(build_preprocessor(scale=False),
                                       RandomForestClassifier(n_estimators=100, random_state=42)),
        'gradient_boosting': make_pipeline(build_preprocessor(scale=False),
                                           GradientBoostingClassifier(random_state=42)),
        'svm': make_pipeline(build_preprocessor(scale=True), SVC()),
    }


def train_all_models_and_save(train_df, test_df, test_passenger_ids):
    X = train_df[NUM_COLS + CAT_COLS + BIN_COLS]
    y = train_df['Survived']
    X_predict = test_df[NUM_COLS + CAT_COLS + BIN_COLS]

    # 1) 홀드아웃 검증 (기존과 같은 8:2 분할)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    # 2) 5-fold 교차 검증: 검증셋 179건 한 번만으로는 1건 차이가 0.56%p라 편차를 함께 본다
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = []
    for name, model in get_models().items():
        print(f'[{name}] 학습 중...')
        holdout_acc = accuracy_score(y_val, model.fit(X_train, y_train).predict(X_val))
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
        print(f'  홀드아웃 {holdout_acc:.4f} / 5-fold {cv_scores.mean():.4f} ± {cv_scores.std():.4f}')

        # 제출용 예측은 학습 데이터 전체로 다시 학습한 모델로 생성
        preds = model.fit(X, y).predict(X_predict)
        save_submission(preds, test_passenger_ids, output_path=f'outputs/submission_{name}.csv')
        results.append((name, holdout_acc, cv_scores.mean(), cv_scores.std(), preds))

    # 모델 선택은 분산이 작은 교차 검증 평균 기준
    best = max(results, key=lambda r: r[2])
    save_submission(best[4], test_passenger_ids, output_path='outputs/submission.csv')
    print(f'최고 모델(교차 검증 기준): {best[0]} → outputs/submission.csv')

    results_df = pd.DataFrame([r[:4] for r in results],
                              columns=['Model', 'Accuracy', 'CV_Mean', 'CV_Std'])
    results_df.to_csv('outputs/model_results.csv', index=False)
    print('모델 정확도 저장 완료: outputs/model_results.csv')
