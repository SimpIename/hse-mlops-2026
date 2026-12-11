"""Локальный анализ предсказаний (ДЗ2 п.4). Запуск: streamlit run app.py"""

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

st.set_page_config(page_title="Airbnb predictions", layout="wide")
st.title("Анализ предсказаний цены")
st.caption(
    "Сравнение базовой и новой выборок по распределению предсказаний. "
    "API и Docker не нужны: загрузите CSV или откройте демо."
)


def demo_frames():
    rng = np.random.default_rng(42)
    base = pd.DataFrame(
        {"predicted_price": rng.lognormal(mean=4.6, sigma=0.35, size=400).round(2)}
    )
    new = pd.DataFrame(
        {"predicted_price": rng.lognormal(mean=4.85, sigma=0.40, size=350).round(2)}
    )
    return base, new


def load_csv(uploaded):
    if uploaded is None:
        return None
    return pd.read_csv(uploaded)


def numeric_columns(df):
    return df.select_dtypes(include="number").columns.tolist()


def default_pred_column(columns):
    for i, name in enumerate(columns):
        lowered = name.lower()
        if "pred" in lowered or lowered == "price":
            return i
    return 0


def summary_stats(series):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {
            "Объектов": 0,
            "Среднее": np.nan,
            "Медиана": np.nan,
            "Ст. откл.": np.nan,
            "Мин": np.nan,
            "25%": np.nan,
            "75%": np.nan,
            "Макс": np.nan,
        }
    return {
        "Объектов": int(values.shape[0]),
        "Среднее": float(values.mean()),
        "Медиана": float(values.median()),
        "Ст. откл.": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "Мин": float(values.min()),
        "25%": float(values.quantile(0.25)),
        "75%": float(values.quantile(0.75)),
        "Макс": float(values.max()),
    }


left, right = st.columns(2)
with left:
    base_file = st.file_uploader("Базовая выборка (CSV)", type=["csv"])
with right:
    new_file = st.file_uploader("Новая выборка (CSV)", type=["csv"])

use_demo = st.checkbox(
    "Показать демо-выборки, если файлы не загружены",
    value=True,
)

base_df = load_csv(base_file)
new_df = load_csv(new_file)
if base_df is None and new_df is None and use_demo:
    base_df, new_df = demo_frames()
    st.info("Сейчас показаны синтетические демо-выборки. Загрузите свои CSV, чтобы заменить их.")

if base_df is None:
    st.warning("Загрузите базовую выборку или включите демо.")
    st.stop()

base_cols = numeric_columns(base_df)
if not base_cols:
    st.error("В базовой выборке нет числовых колонок.")
    st.stop()

col_left, col_right = st.columns(2)
with col_left:
    base_col = st.selectbox(
        "Колонка предсказаний (база)",
        base_cols,
        index=default_pred_column(base_cols),
    )
new_col = None
if new_df is not None:
    new_cols = numeric_columns(new_df)
    if not new_cols:
        st.error("В новой выборке нет числовых колонок.")
        st.stop()
    with col_right:
        new_col = st.selectbox(
            "Колонка предсказаний (новая)",
            new_cols,
            index=default_pred_column(new_cols),
        )

samples = [("Базовая", pd.to_numeric(base_df[base_col], errors="coerce"))]
if new_df is not None and new_col is not None:
    samples.append(("Новая", pd.to_numeric(new_df[new_col], errors="coerce")))

st.subheader("Число объектов и статистики")
summary = pd.DataFrame({name: summary_stats(series) for name, series in samples}).T
st.dataframe(summary, use_container_width=True)

plot_df = pd.concat(
    [
        pd.DataFrame(
            {
                "sample": name,
                "predicted_price": pd.to_numeric(series, errors="coerce").dropna().to_numpy(),
            }
        )
        for name, series in samples
    ],
    ignore_index=True,
)

if plot_df.empty:
    st.error("В выбранных колонках нет числовых предсказаний.")
    st.stop()

st.subheader("Распределение предсказаний")
density = (
    alt.Chart(plot_df)
    .transform_density(
        "predicted_price",
        as_=["predicted_price", "density"],
        groupby=["sample"],
    )
    .mark_area(opacity=0.45)
    .encode(
        x=alt.X("predicted_price:Q", title="Предсказанная цена"),
        y=alt.Y("density:Q", title="Плотность"),
        color=alt.Color("sample:N", title="Выборка"),
    )
    .properties(height=320)
)
st.altair_chart(density, use_container_width=True)

st.subheader("Сравнение выборок")
boxplot = (
    alt.Chart(plot_df)
    .mark_boxplot(extent="min-max")
    .encode(
        x=alt.X("sample:N", title="Выборка"),
        y=alt.Y("predicted_price:Q", title="Предсказанная цена"),
        color=alt.Color("sample:N", legend=None),
    )
    .properties(height=320)
)
st.altair_chart(boxplot, use_container_width=True)

if len(samples) == 2:
    base_mean = pd.to_numeric(samples[0][1], errors="coerce").mean()
    new_mean = pd.to_numeric(samples[1][1], errors="coerce").mean()
    st.metric("Разница средних (новая − базовая)", f"{new_mean - base_mean:.2f}")
