# modeling.py
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import pandas as pd

def train_all_models_and_save(train_df, test_df, test_passenger_ids):
    from modules.data_loader import save_submission

    models = {
        "logistic": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
        "svm": make_pipeline(StandardScaler(), SVC())
    }

    # PassengerId는 고유 식별자이므로 학습·예측에서 제외
    X = train_df.drop(columns=["Survived", "PassengerId"])
    X_predict = test_df.drop(columns=["PassengerId"])
    y = train_df["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    results = []
    best_name, best_acc, best_preds = None, -1.0, None

    for name, model in models.items():
        print(f"[{name}] 모델 학습 중...")
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        print(f"[모델 성능] {name} 정확도: {acc:.4f}")

        preds = model.predict(X_predict)

        # passenger_ids 전달
        save_path = f"outputs/submission_{name}.csv"
        save_submission(preds, test_passenger_ids, output_path=save_path)
        print(f" [{name}] 결과 저장 완료: {save_path}")

        results.append((name, acc))
        if acc > best_acc:
            best_name, best_acc, best_preds = name, acc, preds

    save_submission(best_preds, test_passenger_ids, output_path="outputs/submission.csv")
    print(f"최고 정확도 모델({best_name}) 결과 저장 완료: outputs/submission.csv")

    results_df = pd.DataFrame(results, columns=["Model", "Accuracy"])
    results_df.to_csv("outputs/model_results.csv", index=False)
    print("모델 정확도 저장 완료: outputs/model_results.csv")