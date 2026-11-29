from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import streamlit as st


EDA_SNAPSHOT = Path(__file__).with_name(".streamlit-eda-cache-snapshot.zip")
SPLITS = {"Трейн": "train", "Тест": "test"}


def read_eda_file(filename):
    with ZipFile(EDA_SNAPSHOT) as archive:
        return archive.read(filename)


def read_table(filename, index_col=0):
    return pd.read_csv(BytesIO(read_eda_file(filename)), index_col=index_col)


st.set_page_config(page_title="Обзор данных об автомобилях", layout="wide")

st.title("Обзор данных")
charts_tab, data_tab, stats_tab = st.tabs(["Графики", "Данные и очистка", "Статистика"])

with charts_tab:
    st.subheader("Категориальные признаки")
    st.image(read_eda_file("categories.png"), width="stretch")

    st.subheader("Корреляции на трейне")
    corr = read_table("correlations.csv")
    st.image(read_eda_file("correlations.png"), width="stretch")

    st.subheader("Попарные графики")
    split = st.radio("Выборка для попарных графиков", list(SPLITS), horizontal=True)
    st.image(read_eda_file(f"pairplot_{SPLITS[split]}.png"), width="stretch")

with data_tab:
    st.subheader("Исходные данные")
    overview = read_table("overview.csv")
    train_sample = read_table("train_sample.csv")
    st.write(
        f"Трейн — {overview.loc['rows_before', 'train']} строк, "
        f"Тест — {overview.loc['rows_before', 'test']}. "
        f"В каждой таблице {len(train_sample.columns)} столбцов."
    )
    
    with st.expander("30 случайных строк трейна"):
        st.dataframe(train_sample)
    with st.expander("Первые и последние 5 строк теста"):
        st.dataframe(read_table("test_sample.csv"))

    st.subheader("Пропуски и дубликаты")
    missing = read_table("missing.csv").rename(columns={
        "train_before": "Трейн до очистки",
        "test_before": "Тест до очистки",
        "train_after": "Трейн после очистки",
        "test_after": "Тест после очистки",
    })
    st.dataframe(missing.astype("Int64"))
    st.write(
        f"В трейне {overview.loc['rows_in_exact_duplicate_groups', 'train']} строк "
        f"в группах полных дубликатов. После удаления повторов по признакам "
        f"осталось {overview.loc['rows_after', 'train']} строк."
    )

    with st.expander("Строки с одинаковыми признаками"):
        st.dataframe(read_table("duplicates.csv"), height=300)
    
    with st.expander("Значения с неверным форматом"):
        st.dataframe(read_table("invalid_format.csv", index_col=None))
    
    st.caption("Единицы измерения удалены. Пропуски заполнены медианами по трейну, torque удалён.")
    with st.expander("Примеры строк после очистки"):
        st.dataframe(read_table("cleaned_sample.csv", index_col=None))

    st.subheader("Отчёт ydata-profiling")
    if st.toggle("Показать отчёт по исходному трейну"):
        st.iframe(read_eda_file("train_profile.html").decode("utf-8"), height=720)

with stats_tab:
    split = st.radio("Выборка для статистики", list(SPLITS), horizontal=True)
    split_name = SPLITS[split]
    numeric = read_table(f"{split_name}_numeric.csv")
    categorical = read_table(f"{split_name}_categorical.csv").T
    
    st.subheader("Числовые признаки")
    st.dataframe(numeric.round(2))

    st.subheader("Категориальные признаки")
    st.dataframe(categorical)
