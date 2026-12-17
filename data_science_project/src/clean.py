"""Build a customer-level purchase history with one row per qualifying invoice."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_WORKBOOK = PROJECT_ROOT / "data" / "raw" / "Online Retail.xlsx"
PROCESSED_ORDERS = PROJECT_ROOT / "data" / "processed" / "orders.csv"
IDENTIFIER_TYPES = {"InvoiceNo": "string", "StockCode": "string", "CustomerID": "string"}
NON_MERCHANDISE_CODES = {"BANK CHARGES", "C2", "DOT", "M", "POST"}


def read_transactions(path=RAW_WORKBOOK):
    return pd.read_excel(path, sheet_name="Online Retail", engine="openpyxl", dtype=IDENTIFIER_TYPES)


def build_orders(transactions):
    """Filter purchase lines and return invoice totals with sequential audit counts."""
    audit = {"Source invoice lines": len(transactions)}
    lines = transactions.drop_duplicates()
    audit["Exact repeats removed"] = len(transactions) - len(lines)

    sale = lines["InvoiceNo"].notna() & ~lines["InvoiceNo"].str.upper().str.startswith("C", na=False)
    identified = lines["CustomerID"].notna() & lines["InvoiceDate"].notna()
    paid = (lines["Quantity"].gt(0) & lines["UnitPrice"].gt(0)).fillna(False)
    product_code = lines["StockCode"].str.strip().str.upper()
    merchandise = product_code.fillna("").ne("") & ~product_code.isin(NON_MERCHANDISE_CODES)
    eligible = sale & identified & paid & merchandise
    audit["Missing or cancellation invoice lines removed"] = int((~sale).sum())
    audit["Remaining lines without a customer ID or date removed"] = int((sale & ~identified).sum())
    audit["Remaining lines with nonpositive or missing quantity or price removed"] = int(
        (sale & identified & ~paid).sum()
    )
    audit["Remaining lines without a merchandise code removed"] = int((sale & identified & paid & ~merchandise).sum())

    purchases = lines.loc[eligible].copy()
    grouped = purchases.groupby("InvoiceNo", sort=False)
    inconsistent = grouped[["CustomerID", "Country"]].nunique(dropna=False).gt(1).any(axis=1)
    if inconsistent.any():
        invoice = inconsistent[inconsistent].index[0]
        raise ValueError(f"Conflicting customer or country on qualifying invoice {invoice}")

    purchases["line_value_gbp"] = purchases["Quantity"] * purchases["UnitPrice"]
    orders = grouped.agg(
        customer_id=("CustomerID", "first"),
        order_date=("InvoiceDate", "max"),
        country=("Country", "first"),
        line_count=("Quantity", "size"),
        units=("Quantity", "sum"),
        merchandise_value_gbp=("line_value_gbp", "sum"),
    )
    orders = orders.reset_index(names="invoice_no").sort_values(["order_date", "invoice_no"], ignore_index=True)
    audit["Qualifying invoice lines"] = len(purchases)
    audit["Qualifying orders"] = len(orders)
    audit["Customers with a qualifying order"] = orders["customer_id"].nunique()
    audit["Qualifying orders with multiple line timestamps"] = int(grouped["InvoiceDate"].nunique().gt(1).sum())
    return orders, audit


def write_orders(orders, path=PROCESSED_ORDERS):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as output:
        temporary_path = Path(output.name)
        try:
            orders.to_csv(output, index=False)
            output.close()
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)


if __name__ == "__main__":
    orders, audit = build_orders(read_transactions())
    write_orders(orders)
    for label, count in audit.items():
        print(f"{label}: {count:,}")
    print(f"Saved {PROCESSED_ORDERS}")
