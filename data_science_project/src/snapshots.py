"""Build customer features and outcomes relative to a scoring date."""

from pathlib import Path

import pandas as pd


ORDERS_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "orders.csv"
DEVELOPMENT_DATES = pd.date_range("2011-04-01", "2011-09-01", freq="MS")
HOLDOUT_DATES = pd.date_range("2011-10-01", "2011-11-01", freq="MS")
HISTORY_WINDOW = pd.Timedelta(days=90)
OUTCOME_WINDOW = pd.Timedelta(days=30)


def load_orders(path=ORDERS_PATH):
    return pd.read_csv(path, dtype={"invoice_no": "string", "customer_id": "string"}, parse_dates=["order_date"])


def build_snapshot(orders, scoring_date):
    """Return one row per existing customer with a fully observed outcome window."""
    cutoff = pd.Timestamp(scoring_date)
    start = cutoff - HISTORY_WINDOW
    end = cutoff + OUTCOME_WINDOW
    dates = orders["order_date"]
    if start < dates.min() or end > dates.max():
        raise ValueError(f"Incomplete history or outcome window for scoring date {cutoff.date()}")

    history = orders.loc[dates < cutoff]
    snapshot = history.groupby("customer_id").agg(
        last_order_date=("order_date", "max"),
        prior_orders=("invoice_no", "size"),
    )
    snapshot["recency_days"] = (cutoff - snapshot.pop("last_order_date")) / pd.Timedelta(days=1)

    recent = history.loc[history["order_date"] >= start]
    recent_features = recent.groupby("customer_id").agg(
        orders_last_90d=("invoice_no", "size"),
        merchandise_value_last_90d_gbp=("merchandise_value_gbp", "sum"),
    )
    snapshot = snapshot.join(recent_features).fillna({"orders_last_90d": 0, "merchandise_value_last_90d_gbp": 0})
    snapshot["orders_last_90d"] = snapshot["orders_last_90d"].astype(int)

    returning = orders.loc[dates.ge(cutoff) & dates.lt(end), "customer_id"]
    snapshot["returned_30d"] = snapshot.index.isin(returning)
    snapshot["scoring_date"] = cutoff
    return snapshot.reset_index()
