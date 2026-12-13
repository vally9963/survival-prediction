# modeling.py
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd

def train_model(df, model_type="logistic"):
    """
    전처리된 데이터프레임을 받아 모델 학습 수행

    Parameters:
        df (pd.DataFrame): 전처리된 데이터셋 (타겟 포함)
        model_type (str): 사용할 모델 ('logistic' 또는 'random_forest')

    Returns:
        model: 학습된 모델 객체
        X_test, y_test: 평가용 테스트 세트
        y_pred: 예측 결과
    """
    # 타겟과 피처 분리
    # 타켓 : 예측하고 싶은값 (타이타닉의경우 승격이 살았는지0 죽었는지1)
    X = df.drop("Survived", axis=1) # 피처 (타겟을 예측하기 위해 모델에 제공되는 모든 데이터)
    y = df["Survived"] # 타켓

    # 학습용/테스트용 데이터 분리
    X_train, X_test, y_train, y_test = train_test_split( 
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 모델 선택
    if model_type == "logistic":
        model = LogisticRegression(max_iter=1000)
    elif model_type == "random_forest":
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    elif model_type == "gradient_boosting":
        model = GradientBoostingClassifier()
    elif model_type == "svm":
        model = SVC()
    else:
        raise ValueError("지원하지 않는 모델 타입입니다. 'logistic', 'random_forest', 'gradient_boosting', 'svm' 중 하나를 사용하세요")

    # 모델 학습
    model.fit(X_train, y_train)

    # 예측 및 평가
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"[모델 성능] {model_type} 정확도: {acc:.4f}")

    return model, X_test, y_test, y_pred

def train_all_models_and_save(train_df, test_df, test_passenger_ids):
    from modules.data_loader import save_submission

    models = {
        "logistic": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "gradient_boosting": GradientBoostingClassifier(),
        "svm": SVC()
    }

    X = train_df.drop("Survived", axis=1)
    y = train_df["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    results = []

    for name, model in models.items():
        print(f"[{name}] 모델 학습 중...")
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        print(f"[모델 성능] {name} 정확도: {acc:.4f}")

        preds = model.predict(test_df)

        # passenger_ids 전달
        save_path = f"outputs/submission_{name}.csv"
        save_submission(preds, test_passenger_ids, output_path=save_path)
        print(f" [{name}] 결과 저장 완료: {save_path}")

        results.append((name, acc))

    results_df = pd.DataFrame(results, columns=["Model", "Accuracy"])
    results_df.to_csv("outputs/model_results.csv", index=False)
    print("모델 정확도 저장 완료: outputs/model_results.csv")