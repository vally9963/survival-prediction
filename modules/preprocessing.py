# preprocessing.py
import pandas as pd

def preprocess(df):
    """
    타이타닉 생존 예측용 데이터 전처리 함수
    결측치 처리, 인코딩 등 모델 학습 전 데이터 정제를 수행함
    """

    # 1. Age - 중앙값으로 대체
    # 이유: 수치형 변수이며, 평균보다 이상치에 덜 민감한 중앙값을 사용하는 것이 안전함
    df['Age'] = df['Age'].fillna(df['Age'].median())

    # 2. Embarked - 최빈값으로 대체
    # 이유: 명목형 변수(크기 비교가 의미 없는 데이터)이며, 최빈값으로 채우는 것이 일반적임
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

    # 3. Cabin - 대부분 비어 있으므로 "Unknown"으로 채움
    # 이유: Cabin은 70% 이상 결측
    df['Cabin'] = df['Cabin'].fillna('Unknown')

    # 4. 티켓값 - 중앙값으로 대체
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())

    # 5. Name 컬럼에서 Title(호칭) 추출
    # 예: Mr, Miss, Mrs, Master, Dr, Rev 등 → 사회적 지위나 성별, 나이와 관련된 의미 포함
    df['Title'] = (
        df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False) # 정규표현식으로 호칭 추출
                  .replace({'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs'})  # 유사 호칭 정리
                  .replace(['Lady', 'Countess', 'Capt', 'Col', 'Don',
                            'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')  # 희귀 호칭 그룹화
    )

    # 6. 범주형 변수 인코딩
    # 문자형 데이터를 숫자로 변환 > 머신러닝 모델이 처리 하기위해
    
    # 7. 성별 인코딩
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1}).fillna(-1)  

    # 8. 탑승 항구 인코딩
    df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2}).fillna(-1)  

    # 6. Title 인코딩: 숫자로 변환
    title_mapping = {'Mr': 0, 'Miss': 1, 'Mrs': 2, 'Master': 3, 'Rare': 4}
    df['Title'] = df['Title'].map(title_mapping).fillna(4)  # 예외는 Rare로 처리

    # 7. 불필요한 컬럼 제거
    # PassengerId: 고유 식별자라 의미 없음
    # Name, Ticket, Cabin: 이미 의미 추출 완료되었거나 너무 복잡하거나 결측률 높음
    df.drop(columns=[col for col in ['Name', 'Ticket', 'Cabin'] if col in df.columns], inplace=True)

    return df
