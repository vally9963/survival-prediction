# preprocessing.py
import pandas as pd

TITLES = ['Mr', 'Miss', 'Mrs', 'Master', 'Rare']


def preprocess(df):
    """
    타이타닉 생존 예측용 특성 생성 함수

    데이터마다 따로 계산되는 값(중앙값, 최빈값 등)은 여기서 채우지 않는다.
    결측치 대체와 인코딩은 modeling.py의 파이프라인에서 '학습 데이터로만' fit한 뒤
    검증·테스트 데이터에 같은 값을 적용한다. (데이터 누수 방지)
    """
    df = df.copy()

    # 1. Name 컬럼에서 Title(호칭) 추출
    # 예: Mr, Miss, Mrs, Master → 성별, 나이대, 사회적 지위 정보를 담고 있음
    title = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
    title = title.replace({'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs'})  # 유사 호칭 정리
    df['Title'] = title.where(title.isin(TITLES), 'Rare')                 # 나머지 희귀 호칭은 Rare

    # 2. 성별: 값이 두 개뿐인 이진 변수라 0/1 매핑으로 충분 (순서 문제 없음)
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

    # 3. 불필요한 컬럼 제거
    # Name: Title 추출 완료 / Ticket: 형식이 제각각 / Cabin: 70% 이상 결측
    df = df.drop(columns=[c for c in ['Name', 'Ticket', 'Cabin'] if c in df.columns])

    # Embarked, Title은 문자열 그대로 둔다 → 파이프라인에서 원-핫 인코딩
    return df
