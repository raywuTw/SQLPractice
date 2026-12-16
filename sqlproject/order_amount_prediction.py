from pathlib import Path

import pandas as pd
import streamlit as st


def fit_net_price_ratio(items: pd.DataFrame) -> float:
    historical_orders = (
        items.assign(list_amount=items["unit_price"] * items["quantity"])
        .groupby("order_id")[["list_amount", "subtotal"]]
        .sum(skipna=False)
        .dropna()
    )
    list_amount = historical_orders["list_amount"]
    squared_amount_sum = list_amount.pow(2).sum()
    if squared_amount_sum == 0:
        raise ValueError("需要有標價和折後金額的歷史訂單。")

    # Fit a line through the origin from each order's list amount to its subtotal.
    return float(list_amount.mul(historical_orders["subtotal"]).sum() / squared_amount_sum)


def render_order_amount_prediction(data_dir: Path) -> None:
    st.title("訂單金額預測")
    st.caption("選擇商品並輸入件數，估算整筆訂單的折後商品金額。運費另計。")

    try:
        items = pd.read_csv(
            data_dir / "orderitems.csv",
            encoding="utf-8-sig",
            usecols=["order_id", "unit_price", "quantity", "subtotal"],
            dtype={"order_id": "string", "unit_price": "float64", "subtotal": "float64"},
        )
        catalog = (
            pd.read_csv(
                data_dir / "products.csv",
                encoding="utf-8-sig",
                usecols=["product_id", "product_name", "unit_price"],
                dtype={"product_id": "string", "unit_price": "float64"},
            )
            .dropna()
            .sort_values("product_name")
            .set_index("product_id", verify_integrity=True)
        )
        price_ratio = fit_net_price_ratio(items)
    except (OSError, ValueError) as exc:
        st.error(f"無法建立訂單金額預測模型。{exc}")
        return

    if catalog.empty:
        st.info("目前沒有可選擇的商品。")
        return

    product_names = catalog["product_name"].to_dict()
    selected_products = st.multiselect(
        "商品", product_names, format_func=product_names.__getitem__, placeholder="搜尋商品名稱"
    )

    with st.form("order_amount_prediction"):
        quantities = {
            product_id: st.number_input(
                f"{product_names[product_id]} 件數",
                min_value=1,
                value=1,
                step=1,
                key=f"amount_quantity_{product_id}",
            )
            for product_id in selected_products
        }
        submitted = st.form_submit_button(
            "預測訂單金額", type="primary", disabled=not selected_products
        )

    if submitted:
        prediction = catalog.loc[selected_products, ["product_name", "unit_price"]].copy()
        prediction["quantity"] = pd.Series(quantities)
        prediction["predicted_subtotal"] = (
            prediction["unit_price"] * prediction["quantity"] * price_ratio
        ).round(2)

        st.metric("預測訂單金額", f"{prediction['predicted_subtotal'].sum():,.2f} 元")
        st.dataframe(
            prediction[["product_name", "quantity", "predicted_subtotal"]],
            hide_index=True,
            column_config={
                "product_name": "商品",
                "quantity": st.column_config.NumberColumn("件數", format="%,d"),
                "predicted_subtotal": st.column_config.NumberColumn("預測小計（元）", format="%,.2f"),
            },
        )

    st.caption("預測以商品標價和歷史訂單的折後金額估算，實際金額取決於結帳折扣。")
