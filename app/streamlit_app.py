from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from streamlit import runtime

from src import config
from src.predict import predict_pair
from src.transformer_model import transformer_model_exists

EXAMPLES = {
    "Пример MATCH": {
        "title": "В Москве открылась новая станция метро",
        "text": "В Москве состоялось открытие новой станции метро. Пассажиры смогут пользоваться новой линией уже сегодня.",
    },
    "Пример MISMATCH": {
        "title": "В Москве открылась новая станция метро",
        "text": "Геймер в Москве играл в компьютерную игру и умер от инсульта.",
    },
    "Сложный пример": {
        "title": "В Москве открылась новая станция метро",
        "text": "В Санкт-Петербурге началось строительство новой трамвайной линии.",
    },
}


def _confidence_label(score: float) -> str:
    if score >= 0.75:
        return "Высокая уверенность"
    if score >= 0.55:
        return "Средняя уверенность"
    if score >= 0.45:
        return "Неуверенная зона"
    return "Низкая вероятность соответствия"


st.set_page_config(page_title="RuNews Headline Consistency")

st.title("RuNews Headline Consistency")
st.caption("Проверка соответствия заголовка тексту новости")

tfidf_exists = config.MODEL_PATH.exists() and config.VECTORIZER_PATH.exists()
transformer_exists = transformer_model_exists()
if not tfidf_exists and not transformer_exists:
    st.warning("Модель не найдена. Сначала запустите main.py и обучите модель через пункт 2.")
    st.stop()

default_example = EXAMPLES["Пример MATCH"]
if "title" not in st.session_state:
    st.session_state.title = default_example["title"]
if "text" not in st.session_state:
    st.session_state.text = default_example["text"]

button_columns = st.columns(3)
for column, (label, example) in zip(button_columns, EXAMPLES.items()):
    if column.button(label, use_container_width=True):
        st.session_state.title = example["title"]
        st.session_state.text = example["text"]

title = st.text_input("Заголовок новости", key="title")
text = st.text_area("Текст новости", key="text", height=220)
threshold = st.slider("Порог", min_value=0.0, max_value=1.0, value=config.DEFAULT_THRESHOLD, step=0.01)

if st.button("Проверить соответствие", type="primary"):
    try:
        result = predict_pair(title, text, threshold=threshold, model_type="auto")
    except FileNotFoundError:
        st.warning("Модель не найдена. Сначала запустите main.py и обучите модель через пункт 2.")
        st.stop()
    except Exception as exc:
        st.error(f"Не удалось выполнить проверку: {exc}")
        st.stop()

    score = float(result["score"])
    decision = result["prediction"]
    st.metric("Оценка соответствия", f"{score:.3f}")
    st.subheader(decision)
    st.write(_confidence_label(score))
    if decision == "MATCH":
        st.write("Заголовок выглядит согласованным с текстом новости.")
    else:
        st.write("Заголовок, вероятно, не соответствует тексту новости.")
