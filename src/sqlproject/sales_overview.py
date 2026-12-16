from pathlib import Path

import pandas as pd
import streamlit as st


def load_sales(data_dir: Path) -> tuple[pd.Series, pd.DataFrame]:
    orders = pd.read_csv(
        data_dir / "orders.csv",
        encoding="utf-8-sig",
        usecols=["order_id", "customer_id", "order_date", "payment_status"],
        dtype={"order_id": "string", "customer_id": "string"},
    )
    items = pd.read_csv(
        data_dir / "orderitems.csv",
        encoding="utf-8-sig",
        usecols=["order_id", "product_id", "subtotal"],
        dtype={"order_id": "string", "product_id": "string", "subtotal": "float64"},
    )
    customers = pd.read_csv(
        data_dir / "customer.csv",
        encoding="utf-8-sig",
        usecols=["customer_id", "gender"],
        dtype={"customer_id": "string"},
    )
    products = pd.read_csv(
        data_dir / "products.csv",
        encoding="utf-8-sig",
        usecols=["product_id", "category"],
        dtype={"product_id": "string"},
    )

    order_dates = (
        pd.to_datetime(orders["order_date"], format="mixed", utc=True)
        .dt.tz_convert("Asia/Taipei")
        .dt.tz_localize(None)
    )
    if order_dates.isna().any():
        raise ValueError("orders.csv 有缺少下單日期的訂單。")

    orders["order_date"] = order_dates
    orders["year"] = order_dates.dt.year
    paid_orders = orders.loc[orders["payment_status"].eq("已付款")]
    sales = (
        paid_orders.merge(customers, how="left", on="customer_id", validate="many_to_one")
        .merge(items, how="left", on="order_id", validate="one_to_many")
        .merge(products, how="left", on="product_id", validate="many_to_one")
        .fillna({"gender": "未提供", "category": "未分類", "subtotal": 0})
    )
    return order_dates, sales


def render_sales_overview(data_dir: Path) -> None:
    st.title("電商營收概覽")
    st.caption(
        "訂單數計入已付款訂單，營收採折後商品小計，運費另計。"
        "平均每筆訂單營收為總營收除以訂單數，日期以台灣時間計算。"
    )

    try:
        order_dates, sales = load_sales(data_dir)
    except (OSError, ValueError) as exc:
        st.error(f"無法載入訂單資料。{exc}")
        return

    if order_dates.empty:
        st.info("目前沒有訂單資料。")
        return

    years = sorted(order_dates.dt.year.unique())
    annual = (
        sales.groupby("year")
        .agg(total_revenue=("subtotal", "sum"), order_count=("order_id", "nunique"))
        .reindex(years, fill_value=0)
    )
    annual["average_revenue"] = annual["total_revenue"].div(
        annual["order_count"].where(annual["order_count"].gt(0))
    )

    st.subheader("年度營收與訂單")
    st.caption(f"資料期間 {order_dates.min():%Y-%m-%d} 至 {order_dates.max():%Y-%m-%d}")
    st.dataframe(
        annual.reset_index(),
        hide_index=True,
        column_config={
            "year": st.column_config.NumberColumn("年度", format="%d"),
            "total_revenue": st.column_config.NumberColumn("總營收（元）", format="%,.2f"),
            "order_count": st.column_config.NumberColumn("訂單數", format="%,d"),
            "average_revenue": st.column_config.NumberColumn(
                "平均每筆訂單營收（元）", format="%,.2f"
            ),
        },
    )

    st.divider()
    selected_year = st.segmented_control(
        "圖表年度", ["全部年度", *years], default="全部年度"
    )
    if selected_year in years:
        sales = sales.loc[sales["year"].eq(selected_year)]
        order_dates = order_dates.loc[order_dates.dt.year.eq(selected_year)]

    months = pd.period_range(order_dates.min(), order_dates.max(), freq="M").to_timestamp()
    monthly = (
        sales.groupby(pd.Grouper(key="order_date", freq="MS"))["subtotal"]
        .sum()
        .reindex(months, fill_value=0)
        .rename_axis("月份")
        .reset_index(name="營收（元）")
    )
    st.subheader("每月營收趨勢")
    st.line_chart(monthly, x="月份", y="營收（元）", color="#2563EB", height=300)

    if sales.empty:
        st.info("這段期間沒有已付款訂單，沒有可按性別或商品分類呈現的營收。")
        return

    gender_revenue = sales.groupby("gender", as_index=False).agg(revenue=("subtotal", "sum"))
    st.subheader("依性別區分營收")
    st.bar_chart(
        gender_revenue,
        x="gender",
        y="revenue",
        x_label="性別",
        y_label="營收（元）",
        horizontal=False,
        color="#0F766E",
        height=320,
    )
    st.caption("「未提供」包含顧客資料缺漏或未填性別的訂單。")

    category_revenue = (
        sales.groupby("category", as_index=False)
        .agg(revenue=("subtotal", "sum"))
        .sort_values("revenue", ascending=False, ignore_index=True)
    )
    st.subheader("依商品分類區分營收")
    st.bar_chart(
        category_revenue,
        x="category",
        y="revenue",
        x_label="商品分類",
        y_label="營收（元）",
        horizontal=True,
        sort=False,
        color="#4F46E5",
        height=320,
    )
