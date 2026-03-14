import pandas as pd
from pathlib import Path


def load_data(file_path: str | None = None):

    if file_path is None:
        file_path = "sales_clean.csv" if Path("sales_clean.csv").exists() else "data.csv"

    df = pd.read_csv(file_path)

    # Drop accidental index columns from prior CSV exports.
    unnamed_cols = [col for col in df.columns if str(col).startswith("Unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    # Normalize text columns so duplicates with extra spaces/case differences collapse.
    for col in ["region", "product"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    if "quantity" in df.columns:
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    if "profit" in df.columns:
        df["profit"] = pd.to_numeric(df["profit"], errors="coerce")
    if "revenue" in df.columns:
        df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce")

    required_numeric = [col for col in ["quantity", "profit", "revenue"] if col in df.columns]
    if required_numeric:
        df = df.dropna(subset=required_numeric)

    if "quantity" in df.columns:
        df["quantity"] = df["quantity"].astype(int)

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])

    # Guard against accidental duplicated business records in deployment copies.
    dedupe_keys = [
        col
        for col in ["date", "region", "product", "quantity", "profit", "revenue"]
        if col in df.columns
    ]
    if dedupe_keys:
        df = df.drop_duplicates(subset=dedupe_keys).reset_index(drop=True)
    else:
        df = df.drop_duplicates().reset_index(drop=True)

    return df
