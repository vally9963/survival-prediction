# data_loader.py
import pandas as pd
from pathlib import Path

def load_data(dataset_name="titanic", file_type="train"):
    """
    지정한 데이터셋의 train/test 파일을 불러오는 함수

    Parameters:
        dataset_name (str): 사고 유형 (기본값: 'titanic')
        file_type (str): 'train' 또는 'test'

    Returns:
        pd.DataFrame: 불러온 데이터프레임
    """
    root = Path(__file__).resolve().parents[1]  # survival-prediction/ 기준
    file_path = root / "datasets" / dataset_name / f"{file_type}.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {file_path}")

    return pd.read_csv(file_path)


def save_submission(preds, passenger_ids, output_path):
    """
    예측 결과를 데이콘 제출용 CSV 형식으로 저장

    Parameters:
        preds (array-like): 생존 여부 예측 결과 (0 또는 1)
        passenger_ids (array-like): 테스트 데이터의 PassengerId
        output_path (str or Path): 저장할 파일 경로
    """
    submission = pd.DataFrame({
        "PassengerId": passenger_ids,
        "Survived": preds
    })
    submission.to_csv(output_path, index=False)