from pathlib import Path

import streamlit as st

from sqlproject.member_prediction import render_member_prediction
from sqlproject.order_amount_prediction import render_order_amount_prediction
from sqlproject.sales_overview import render_sales_overview

DATA_DIR = Path(__file__).resolve().parent


def sales_overview() -> None:
    render_sales_overview(DATA_DIR)


def member_prediction() -> None:
    render_member_prediction(DATA_DIR)


def order_amount_prediction() -> None:
    render_order_amount_prediction(DATA_DIR)


st.set_page_config(page_title="電商資料儀表板", layout="wide")
st.navigation(
    [
        st.Page(sales_overview, title="營收概覽", default=True),
        st.Page(member_prediction, title="銀卡會員預測", url_path="silver-member-prediction"),
        st.Page(order_amount_prediction, title="訂單金額預測", url_path="order-amount-prediction"),
    ]
).run()
