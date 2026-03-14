import numpy as np
import pandas as pd
from pathlib import Path

try:
    import matplotlib
    # Use a headless backend so environments like Replit don't load Tkinter.
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def choose_best_metric_for_problem(target_name: str, target_dtype: str) -> str:
    """Choose the primary metric based on the project goal and target type."""
    if "float" in target_dtype or "int" in target_dtype:
        return (
            f"Primary metric for predicting {target_name}: MAE\n"
            "Reason: This is a regression problem with a continuous target. MAE is in the same unit as revenue, "
            "easy for business teams to interpret, and less sensitive to outliers than MSE.\n"
            "Secondary metrics to track: RMSE and R2."
        )

    return (
        f"Primary metric for predicting {target_name}: Accuracy/F1\n"
        "Reason: Target appears categorical, so this would be a classification setup."
    )


def summarize_data(df: pd.DataFrame) -> dict:
    summary = {
        "shape": df.shape,
        "columns": list(df.columns),
        "missing_values": df.isna().sum().to_dict(),
        "duplicates": int(df.duplicated().sum()),
    }
    return summary


def detect_patterns(df: pd.DataFrame) -> dict:
    patterns = {}

    if {"region", "revenue"}.issubset(df.columns):
        patterns["top_regions_by_avg_revenue"] = (
            df.groupby("region", as_index=False)["revenue"]
            .mean()
            .sort_values("revenue", ascending=False)
        )

    if {"product", "revenue"}.issubset(df.columns):
        patterns["top_products_by_avg_revenue"] = (
            df.groupby("product", as_index=False)["revenue"]
            .mean()
            .sort_values("revenue", ascending=False)
        )

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) > 1:
        corr = df[numeric_cols].corr(numeric_only=True)
        patterns["numeric_correlations"] = corr

        if "profit" in corr.columns and "revenue" in corr.columns:
            patterns["profit_revenue_correlation"] = float(corr.loc["profit", "revenue"])

    if "date" in df.columns and "revenue" in df.columns:
        date_df = df.copy()
        date_df["date"] = pd.to_datetime(date_df["date"], errors="coerce")
        monthly = (
            date_df.dropna(subset=["date"])
            .groupby(date_df["date"].dt.to_period("M"))["revenue"]
            .mean()
            .reset_index()
        )
        monthly["date"] = monthly["date"].astype(str)
        patterns["monthly_avg_revenue"] = monthly

    return patterns


def detect_outliers_iqr(df: pd.DataFrame, numeric_cols: list[str]) -> dict:
    outlier_report = {}
    outlier_rows = pd.DataFrame(index=df.index)

    for col in numeric_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        col_outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
        outlier_report[col] = {
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound),
            "outlier_count": int(col_outliers.sum()),
        }

        outlier_rows[col] = col_outliers

    outlier_report["rows_with_any_outlier"] = int(outlier_rows.any(axis=1).sum())
    return outlier_report


def generate_visualizations(df: pd.DataFrame, output_dir: str = "eda_outputs") -> list[str]:
    saved_files = []

    if plt is None:
        print("\nVisualization skipped: matplotlib is not installed.")
        return saved_files

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if {"region", "revenue"}.issubset(df.columns):
        region_avg = df.groupby("region", as_index=False)["revenue"].mean()
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(region_avg["region"], region_avg["revenue"], color="#2f6c8f")
        ax.set_title("Average Revenue by Region")
        ax.set_xlabel("Region")
        ax.set_ylabel("Average Revenue")
        fig.tight_layout()
        chart_path = output_path / "revenue_by_region.png"
        fig.savefig(chart_path, dpi=120)
        plt.close(fig)
        saved_files.append(str(chart_path))

    if {"product", "revenue"}.issubset(df.columns):
        product_avg = df.groupby("product", as_index=False)["revenue"].mean()
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(product_avg["product"], product_avg["revenue"], color="#d67d2f")
        ax.set_title("Average Revenue by Product")
        ax.set_xlabel("Product")
        ax.set_ylabel("Average Revenue")
        fig.tight_layout()
        chart_path = output_path / "revenue_by_product.png"
        fig.savefig(chart_path, dpi=120)
        plt.close(fig)
        saved_files.append(str(chart_path))

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) > 1:
        corr = df[numeric_cols].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.index)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right")
        ax.set_yticklabels(corr.index)
        ax.set_title("Correlation Heatmap")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        chart_path = output_path / "correlation_heatmap.png"
        fig.savefig(chart_path, dpi=120)
        plt.close(fig)
        saved_files.append(str(chart_path))

    if "date" in df.columns and "revenue" in df.columns:
        date_df = df.copy()
        date_df["date"] = pd.to_datetime(date_df["date"], errors="coerce")
        date_df = date_df.dropna(subset=["date"]).sort_values("date")
        if not date_df.empty:
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.plot(date_df["date"], date_df["revenue"], color="#3a9d5d", linewidth=2)
            ax.set_title("Revenue Trend Over Time")
            ax.set_xlabel("Date")
            ax.set_ylabel("Revenue")
            fig.autofmt_xdate()
            fig.tight_layout()
            chart_path = output_path / "revenue_trend.png"
            fig.savefig(chart_path, dpi=120)
            plt.close(fig)
            saved_files.append(str(chart_path))

    if numeric_cols:
        fig, ax = plt.subplots(figsize=(10, 6))
        df[numeric_cols].boxplot(ax=ax)
        ax.set_title("Numeric Features Boxplot (Outlier View)")
        ax.set_ylabel("Value")
        fig.tight_layout()
        chart_path = output_path / "numeric_boxplot.png"
        fig.savefig(chart_path, dpi=120)
        plt.close(fig)
        saved_files.append(str(chart_path))

    return saved_files


def run_eda(file_path: str = "data.csv") -> None:
    df = pd.read_csv(file_path)

    print("\nEDA Report")
    print("=" * 50)

    summary = summarize_data(df)
    print("\n1) Dataset Summary")
    print("-" * 50)
    print("Shape:", summary["shape"])
    print("Columns:", summary["columns"])
    print("Missing values:", summary["missing_values"])
    print("Duplicate rows:", summary["duplicates"])

    print("\n2) Best Metric Selection")
    print("-" * 50)
    target_name = "revenue" if "revenue" in df.columns else "target"
    target_dtype = str(df[target_name].dtype) if target_name in df.columns else "unknown"
    metric_advice = choose_best_metric_for_problem(target_name, target_dtype)
    print(metric_advice)

    print("\n3) Pattern Detection")
    print("-" * 50)
    patterns = detect_patterns(df)

    if "top_regions_by_avg_revenue" in patterns:
        print("\nAverage revenue by region:")
        print(patterns["top_regions_by_avg_revenue"].to_string(index=False))

    if "top_products_by_avg_revenue" in patterns:
        print("\nAverage revenue by product:")
        print(patterns["top_products_by_avg_revenue"].to_string(index=False))

    if "profit_revenue_correlation" in patterns:
        corr_val = patterns["profit_revenue_correlation"]
        print(f"\nProfit-Revenue correlation: {corr_val:.4f}")
        if abs(corr_val) > 0.9:
            print("Leakage warning: profit is very strongly correlated with revenue. Validate feature definitions.")

    if "monthly_avg_revenue" in patterns and not patterns["monthly_avg_revenue"].empty:
        print("\nMonthly average revenue:")
        print(patterns["monthly_avg_revenue"].to_string(index=False))

    print("\n4) Outlier Detection (IQR)")
    print("-" * 50)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    outlier_report = detect_outliers_iqr(df, numeric_cols)

    for col in numeric_cols:
        details = outlier_report[col]
        print(
            f"{col}: outliers={details['outlier_count']}, "
            f"bounds=({details['lower_bound']:.2f}, {details['upper_bound']:.2f})"
        )

    print("Rows with any numeric outlier:", outlier_report["rows_with_any_outlier"])

    print("\n5) Visual EDA")
    print("-" * 50)
    saved_charts = generate_visualizations(df)
    if saved_charts:
        print("Saved charts:")
        for chart in saved_charts:
            print("-", chart)

    with open("eda_report.txt", "w", encoding="utf-8") as report:
        report.write("EDA Report\n")
        report.write("=" * 50 + "\n")
        report.write(f"Shape: {summary['shape']}\n")
        report.write(f"Columns: {summary['columns']}\n")
        report.write(f"Missing values: {summary['missing_values']}\n")
        report.write(f"Duplicate rows: {summary['duplicates']}\n\n")
        report.write("Best Metric Selection\n")
        report.write(metric_advice + "\n\n")
        report.write("Outlier Summary\n")
        for col in numeric_cols:
            details = outlier_report[col]
            report.write(
                f"{col}: outliers={details['outlier_count']}, "
                f"bounds=({details['lower_bound']:.2f}, {details['upper_bound']:.2f})\n"
            )
        report.write(
            f"Rows with any numeric outlier: {outlier_report['rows_with_any_outlier']}\n"
        )
        report.write("\nSaved Visualizations\n")
        if saved_charts:
            for chart in saved_charts:
                report.write(f"- {chart}\n")
        else:
            report.write("- None (matplotlib unavailable)\n")

    print("\nEDA complete. Saved summary to eda_report.txt")


if __name__ == "__main__":
    run_eda("data.csv")
