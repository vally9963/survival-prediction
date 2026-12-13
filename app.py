# app.py
import pandas as pd
import altair as alt
import streamlit as st
import matplotlib.pyplot as plt
from modules.preprocessing import preprocess

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 필터 라벨
sex_labels = {0: "남성", 1: "여성"}
pclass_labels = {1: "1등급", 2: "2등급", 3: "3등급"}
embarked_labels = {"S": "사우스햄튼(S)", "C": "셰르부르(C)", "Q": "퀸스타운(Q)"}
title_labels = {"Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master", "Rare": "Rare"}

# 역매핑 (선택값 → 원래 숫자값으로)
inv_sex = {v: k for k, v in sex_labels.items()}
inv_pclass = {v: k for k, v in pclass_labels.items()}
inv_embarked = {v: k for k, v in embarked_labels.items()}
inv_title = {v: k for k, v in title_labels.items()}

# 탭 구분
tab1, tab2 = st.tabs(["조건별 생존 결과", "모델 성능 비교"])

# CSV 로드
submission = pd.read_csv("outputs/submission.csv")  # 예측 결과
test = pd.read_csv("datasets/titanic/test.csv")  # 원본 테스트 데이터
test = preprocess(test)

# PassengerId 기준 merge
df = pd.merge(test, submission, on="PassengerId")

with tab1:

    # 필터: 성별, Pclass
    st.sidebar.header("필터")
    selected_sex = st.sidebar.multiselect("성별", list(sex_labels.values()), default=list(sex_labels.values()))
    selected_pclass = st.sidebar.multiselect("등급(Pclass)", list(pclass_labels.values()), default=list(pclass_labels.values()))
    selected_embarked = st.sidebar.multiselect("탑승 항구", list(embarked_labels.values()), default=list(embarked_labels.values()))
    selected_title = st.sidebar.multiselect("호칭 (Title)", list(title_labels.values()), default=list(title_labels.values()))

    # 필터 적용
    filtered_df = df[
        (df["Sex"].isin([inv_sex[s] for s in selected_sex])) &
        (df["Pclass"].isin([inv_pclass[p] for p in selected_pclass])) &
        (df["Embarked"].isin([inv_embarked[e] for e in selected_embarked])) &
        (df["Title"].isin([inv_title[t] for t in selected_title]))
    ]

    # 생존자/사망자 수
    survived = filtered_df["Survived"].sum()
    died = len(filtered_df) - survived

    # 결과 출력
    st.title("생존 예측 결과 - 조건별 시각화")
    st.write(f"**선택된 인원:** {len(filtered_df)}명")
    st.write(f"생존자: {survived} / 사망자: {died}")

    # 바 차트: 생존자/사망자를 나란히, y축은 항상 0부터
    chart_df = pd.DataFrame({
        "결과": ["생존자", "사망자"],
        "인원": [int(survived), int(died)],
    })
    chart = (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X("결과:N", sort=["생존자", "사망자"], title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("인원:Q", scale=alt.Scale(domainMin=0, zero=True), title="인원(명)"),
            color=alt.Color(
                "결과:N",
                scale=alt.Scale(domain=["생존자", "사망자"], range=["#4C9AFF", "#E5484D"]),
                legend=None,
            ),
            tooltip=["결과", "인원"],
        )
    )
    labels = chart.mark_text(dy=-8).encode(text="인원:Q", color=alt.value("#333"))
    st.altair_chart(chart + labels, width="stretch")

with tab2:
    st.title("모델별 성능 비교")

    try:
        results_df = pd.read_csv("outputs/model_results.csv")  # 모델 성능 결과
        st.dataframe(results_df)

        fig, ax = plt.subplots()
        # 5-fold 교차 검증 평균, 오차 막대는 표준편차
        ax.bar(results_df["Model"], results_df["CV_Mean"], yerr=results_df["CV_Std"], capsize=4)
        ax.set_ylim(0.6, 1.0)
        ax.set_ylabel("5-fold 교차 검증 정확도")
        ax.set_title("모델별 정확도 비교")
        st.pyplot(fig)

    except FileNotFoundError:
        st.warning("outputs/model_results.csv 파일을 찾을 수 없습니다.")