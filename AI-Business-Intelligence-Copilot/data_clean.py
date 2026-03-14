import pandas as pd


def clean_sales_data(input_path: str = "data.csv", output_path: str = "sales_clean.csv") -> pd.DataFrame:
    df = pd.read_csv(input_path)

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    numeric_columns = ["quantity", "profit", "revenue"]
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[col for col in numeric_columns if col in df.columns])

    for col in numeric_columns:
        if col in df.columns:
            df[col] = df[col].astype(float)

    if "quantity" in df.columns:
        df["quantity"] = df["quantity"].astype(int)

    df = df.drop_duplicates().reset_index(drop=True)

    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    cleaned_df = clean_sales_data("data.csv", "sales_clean.csv")
    print(f"Cleaned rows: {len(cleaned_df)}")
    print("Saved cleaned dataset to sales_clean.csv")