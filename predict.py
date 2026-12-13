# predict.py
from modules.data_loader import load_data, save_submission
from modules.preprocessing import preprocess
from modules.modeling import train_all_models_and_save
import os

# def predict_and_save():
#     """
#     전체 파이프라인 실행: 학습 → test.csv 예측 → 제출파일 생성

#     Parameters:
#         model_type (str): 사용할 모델 종류 ('logistic','random_forest','gradient_boosting','svm')
#     """

#     model_types = {
#         "logistic": "submission_logistic.csv",
#         "random_forest": "submission_random_forest.csv",
#         "gradient_boosting": "submission_gradient_boosting.csv",
#         "svm": "submission_svm.csv",
#     }

#     # 1. 학습 데이터 로드 및 전처리
#     train_df = load_data("titanic", "train")
#     train_df = preprocess(train_df)

#     # 2. 테스트 데이터 로드 및 전처리
#     test_df = load_data("titanic", "test")
#     test_passenger_ids = test_df["PassengerId"].copy()
#     test_df = preprocess(test_df)

#     for model_type, filename in model_types.items():
#         print(f"[{model_type}] 모델로 예측 중...")

#         # 모델 학습
#         model, _, _, _ = train_model(train_df, model_type=model_type)

#         # 예측 수행
#         predictions = model.predict(test_df)

#         # 제출 파일 생성 및 저장
#         output_path = os.path.join("outputs", filename)
#         save_submission(predictions, passenger_ids=test_passenger_ids, output_path=output_path)

#         print(f"[{model_type}] 결과 저장 완료: {output_path}")

# if __name__ == "__main__":
#     predict_and_save()

train_df = preprocess(load_data("titanic", "train"))
test_df_raw = load_data("titanic", "test")
test_passenger_ids = test_df_raw["PassengerId"]
test_df = preprocess(test_df_raw)

train_all_models_and_save(train_df, test_df, test_passenger_ids)