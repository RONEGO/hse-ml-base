import pandas as pd
import streamlit as st
import streamlit_utils as su


st.set_page_config(page_title="Обзор данных об автомобилях", layout="wide")

st.title("Обзор данных")
charts_tab, data_tab, stats_tab, model_tab = st.tabs(
    ["Графики", "Данные и очистка", "Статистика", "Модель"]
)

with charts_tab:
    st.subheader("Категориальные признаки")
    st.image(su.read_eda_file("categories.png"), width="stretch")

    st.subheader("Корреляции на трейне")
    st.image(su.read_eda_file("correlations.png"), width="stretch")

    st.subheader("Попарные графики")
    split = st.radio("Выборка для попарных графиков", list(su.SPLITS), horizontal=True)
    st.image(su.read_eda_file(f"pairplot_{su.SPLITS[split]}.png"), width="stretch")

with data_tab:
    st.subheader("Исходные данные")
    overview = su.read_table("overview.csv")
    train_sample = su.read_table("train_sample.csv")
    st.write(
        f"Трейн — {overview.loc['rows_before', 'train']} строк, "
        f"Тест — {overview.loc['rows_before', 'test']}. "
        f"В каждой таблице {len(train_sample.columns)} столбцов."
    )
    
    with st.expander("30 случайных строк трейна"):
        st.dataframe(train_sample)
    with st.expander("Первые и последние 5 строк теста"):
        st.dataframe(su.read_table("test_sample.csv"))

    st.subheader("Пропуски и дубликаты")
    missing = su.read_table("missing.csv").rename(columns={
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
        st.dataframe(su.read_table("duplicates.csv"), height=300)
    
    with st.expander("Значения с неверным форматом"):
        st.dataframe(su.read_table("invalid_format.csv", index_col=None))
    
    st.caption("Единицы измерения удалены. Пропуски заполнены медианами по трейну, torque удалён.")
    with st.expander("Примеры строк после очистки"):
        st.dataframe(su.read_table("cleaned_sample.csv", index_col=None))

    st.subheader("Отчёт ydata-profiling")
    if st.toggle("Показать отчёт по исходному трейну"):
        st.iframe(su.read_eda_file("train_profile.html").decode("utf-8"), height=720)

with stats_tab:
    split = st.radio("Выборка для статистики", list(su.SPLITS), horizontal=True)
    split_name = su.SPLITS[split]
    numeric = su.read_table(f"{split_name}_numeric.csv")
    categorical = su.read_table(f"{split_name}_categorical.csv").T
    
    st.subheader("Числовые признаки")
    st.dataframe(numeric.round(2))

    st.subheader("Категориальные признаки")
    st.dataframe(categorical)

with model_tab:
    artifact = su.load_model()
    st.subheader("Коэффициенты Ridge")
    st.bar_chart(
        su.model_coefficients(artifact),
        x="Признак",
        y="Коэффициент",
        y_label="Коэффициент, рупий",
        sort="-Коэффициент",
        height=600,
    )

    st.subheader("Прогноз цены автомобиля")

    mode = st.radio("Способ ввода", ["Вручную", "CSV"], horizontal=True)

    if mode == "Вручную":
        medians = artifact["medians"]
        categories = dict(zip(artifact["cat_features"], artifact["encoder"].categories_))

        with st.form("car_details"):
            numeric_fields, category_fields = st.columns(2)
            with numeric_fields:
                car = {
                    "year": st.number_input("Год выпуска", value=int(medians["year"])),
                    "km_driven": st.number_input("Пробег", value=int(medians["km_driven"])),
                    "mileage": st.number_input("Топливная экономичность", value=float(medians["mileage"])),
                    "engine": st.number_input("Объём двигателя", value=int(medians["engine"])),
                    "max_power": st.number_input("Мощность", value=float(medians["max_power"])),
                }
            with category_fields:
                for column, (label, default) in su.CATEGORY_FIELDS.items():
                    options = list(categories[column])
                    car[column] = st.selectbox(label, options, index=options.index(default))
            
            submitted = st.form_submit_button("Предсказать цену")

        if submitted:
            price = su.predict_prices(pd.DataFrame([car]), artifact)[0]
            st.metric("Предсказанная цена", f"{price:,.0f} рупий")

    else:
        columns = artifact["medians"].index.union(artifact["cat_features"], sort=False)
        st.caption(f"Столбцы CSV — {', '.join(columns)}. Пустые числовые значения заполняются медианами трейна.")
        uploaded_file = st.file_uploader("Выбери CSV с автомобилями", type="csv")
        if uploaded_file is not None:
            try:
                cars = pd.read_csv(uploaded_file)
                prices = su.predict_prices(cars, artifact)
            except ValueError as error:
                st.error(str(error))
            else:
                st.dataframe(cars.assign(predicted_price=prices.round()), hide_index=True)
