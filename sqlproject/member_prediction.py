from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from math import exp, log
from pathlib import Path
from statistics import quantiles

import pandas as pd
import streamlit as st


@dataclass(frozen=True)
class SilverMemberClassifier:
    amount_bins: tuple[float, ...]
    quantity_bins: tuple[float, ...]
    payment_methods: tuple[str, ...]
    class_counts: Counter[bool]
    feature_counts: Counter[tuple[bool, int, int | str]]

    def silver_score(self, amount: float, quantity: int, payment_method: str) -> float:
        values = (
            bisect_right(self.amount_bins, amount),
            bisect_right(self.quantity_bins, quantity),
            payment_method,
        )
        feature_sizes = (
            len(self.amount_bins) + 1,
            len(self.quantity_bins) + 1,
            len(self.payment_methods) + 1,
        )
        # Equal class priors give both classes the same starting weight.
        likelihoods = {
            silver: sum(
                log(
                    (self.feature_counts[silver, index, value] + 1)
                    / (self.class_counts[silver] + size)
                )
                for index, (value, size) in enumerate(zip(values, feature_sizes, strict=True))
            )
            for silver in (False, True)
        }
        return 1 / (1 + exp(likelihoods[False] - likelihoods[True]))


def load_training_orders(data_dir: Path) -> pd.DataFrame:
    orders = pd.read_csv(
        data_dir / "orders.csv",
        encoding="utf-8-sig",
        usecols=["order_id", "customer_id", "payment_method"],
        dtype={"order_id": "string", "customer_id": "string"},
    ).dropna()
    items = pd.read_csv(
        data_dir / "orderitems.csv",
        encoding="utf-8-sig",
        usecols=["order_id", "subtotal", "quantity"],
        dtype={"order_id": "string", "subtotal": "float64", "quantity": "Int64"},
    ).dropna(subset=["order_id"])
    customers = pd.read_csv(
        data_dir / "customer.csv",
        encoding="utf-8-sig",
        usecols=["customer_id", "membership_level"],
        dtype={"customer_id": "string"},
    ).dropna()

    totals = (
        items.groupby("order_id", as_index=False)[["subtotal", "quantity"]]
        .sum(skipna=False)
        .dropna()
    )
    training = orders.merge(totals, on="order_id", validate="one_to_one").merge(
        customers, on="customer_id", validate="many_to_one"
    )
    training["silver"] = training["membership_level"].eq("銀卡會員")
    return training


def fit_classifier(training: pd.DataFrame) -> SilverMemberClassifier:
    class_counts = Counter(training["silver"])
    if len(class_counts) != 2:
        raise ValueError("訓練資料需同時包含銀卡會員與其他會員等級的訂單。")

    amount_bins = tuple(sorted(set(quantiles(training["subtotal"], n=4, method="inclusive"))))
    quantity_bins = tuple(sorted(set(quantiles(training["quantity"], n=4, method="inclusive"))))
    methods = tuple(sorted(training["payment_method"].unique()))
    features = training[["subtotal", "quantity", "payment_method", "silver"]]
    counts = Counter(
        (silver, index, value)
        for amount, quantity, method, silver in features.itertuples(index=False, name=None)
        for index, value in enumerate(
            (bisect_right(amount_bins, amount), bisect_right(quantity_bins, quantity), method)
        )
    )
    return SilverMemberClassifier(amount_bins, quantity_bins, methods, class_counts, counts)


def render_member_prediction(data_dir: Path) -> None:
    st.title("銀卡會員預測")
    st.caption("輸入一筆訂單的交易內容，查看它與現有銀卡會員交易特徵的相似程度。")

    try:
        training = load_training_orders(data_dir)
        classifier = fit_classifier(training)
    except (OSError, ValueError) as exc:
        st.error(f"無法建立銀卡會員分類模型。{exc}")
        return

    with st.form("silver_member_prediction"):
        amount_column, quantity_column = st.columns(2)
        with amount_column:
            amount = st.number_input(
                "訂單折後商品金額（元）", min_value=0.0, value=None, step=100.0, format="%.2f"
            )
        with quantity_column:
            quantity = st.number_input("商品總件數", min_value=1, value=None, step=1)
        payment = st.selectbox("付款方式", classifier.payment_methods, index=None)
        submitted = st.form_submit_button("預測銀卡會員", type="primary")

    if submitted:
        if amount is None or quantity is None or payment is None:
            st.warning("請填寫商品金額、商品總件數和付款方式。")
        else:
            score = classifier.silver_score(amount, quantity, payment)
            st.metric("銀卡會員分類分數", f"{score:.1%}")
            if score >= 0.5:
                st.success("較符合銀卡會員的交易特徵。")
            else:
                st.info("較符合其他會員等級的交易特徵。")

    st.caption(
        f"模型以 {training['customer_id'].nunique()} 位顧客的 {len(training)} 筆訂單訓練，"
        "分類門檻為 50%。預測未來升等需要會員等級歷程。"
    )
