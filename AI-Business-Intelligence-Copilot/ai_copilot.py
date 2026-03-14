import re
import sqlite3
import pandas as pd


NUMERIC_ALIASES = {
    "revenue": ["revenue", "rev", "sales"],
    "quantity": ["quantity", "qty", "unit", "units"],
    "profit": ["profit", "margin"],
}

PREDICTION_WORDS = ["predict", "forecast", "expect", "sell"]
RANK_HIGH_WORDS = ["highest", "top", "most", "high", "max"]
RANK_LOW_WORDS = ["lowest", "least", "low", "min"]


def _format_number(value):
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _detect_metric(question: str, numeric_cols: list[str]) -> str:
    q = question.lower()

    for col, aliases in NUMERIC_ALIASES.items():
        if col in numeric_cols and any(alias in q for alias in aliases):
            return col

    for col in numeric_cols:
        if col.lower() in q:
            return col

    return numeric_cols[0] if numeric_cols else ""


def _detect_dimension(question: str, cat_cols: list[str]) -> str | None:
    q = question.lower()

    for col in cat_cols:
        if col.lower() in q:
            return col

    # Common SQL-style phrasing without explicit column name.
    if "product" in q and "product" in cat_cols:
        return "product"
    if "region" in q and "region" in cat_cols:
        return "region"

    return None


def _build_filtered_df(question: str, df: pd.DataFrame, cat_cols: list[str]) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    q = question.lower()
    filtered_df = df.copy()
    matched_filters = []

    for col in cat_cols:
        for val in df[col].dropna().unique():
            token = str(val).lower()
            if re.search(rf"\b{re.escape(token)}s?\b", q):
                filtered_df = filtered_df[filtered_df[col] == val]
                matched_filters.append((col, str(val)))
                break

    return filtered_df, matched_filters


def _run_sql_query(question: str, df: pd.DataFrame) -> str | None:
    q = question.strip()
    if not re.match(r"^\s*select\b", q, flags=re.IGNORECASE):
        return None

    # Restrict to read-only SELECT queries.
    forbidden = ["insert", "update", "delete", "drop", "alter", "create", "truncate", "attach", "pragma"]
    lowered = q.lower()
    if any(word in lowered for word in forbidden):
        return "Only read-only SELECT queries are allowed."

    conn = sqlite3.connect(":memory:")
    try:
        df.to_sql("sales", conn, if_exists="replace", index=False)
        result_df = pd.read_sql_query(q, conn)
    except Exception as exc:
        return f"SQL error: {exc}. Use table name 'sales'."
    finally:
        conn.close()

    if result_df.empty:
        return "SQL query executed successfully, but returned no rows."

    max_rows = 12
    display_df = result_df.head(max_rows)
    output = display_df.to_string(index=False)
    if len(result_df) > max_rows:
        output += f"\n... showing first {max_rows} of {len(result_df)} rows"
    return output


def _answer_prediction(question: str, model, df: pd.DataFrame) -> str:
    q = question.lower()

    numbers = [int(n) for n in re.findall(r"\d+", q)]
    if len(numbers) < 1:
        return "Please provide quantity. Example: predict revenue for 40 laptops in west."

    quantity = numbers[0]

    expected_features = list(getattr(model, "feature_names_in_", []))
    requires_profit = (not expected_features) or ("profit" in expected_features)

    profit = None
    if requires_profit:
        if len(numbers) >= 2:
            profit = numbers[1]
        else:
            return "Please provide quantity and profit for this model."

    region = None
    for r in ["north", "south", "east", "west"]:
        if re.search(rf"\b{r}\b", q):
            region = r.capitalize()
            break

    product = None
    for p in ["phone", "laptop", "tablet"]:
        if re.search(rf"\b{p}s?\b", q):
            product = p.capitalize()
            break

    if region is None or product is None:
        return "Please specify region and product."

    subset = df[
        (df["region"].str.lower() == region.lower())
        & (df["product"].str.lower() == product.lower())
    ] if {"region", "product", "quantity"}.issubset(df.columns) else pd.DataFrame()

    range_warning = ""
    if not subset.empty:
        q_min = int(subset["quantity"].min())
        q_max = int(subset["quantity"].max())
        if quantity < q_min or quantity > q_max:
            range_warning = (
                f" Warning: requested quantity {quantity} is outside observed range "
                f"for {product} in {region} ({q_min}-{q_max})."
            )

    if expected_features:
        sample_data = {col: 0 for col in expected_features}
        if "quantity" in sample_data:
            sample_data["quantity"] = quantity
        if "profit" in sample_data and profit is not None:
            sample_data["profit"] = profit

        region_col = f"region_{region}"
        product_col = f"product_{product}"
        if region_col in sample_data:
            sample_data[region_col] = 1
        if product_col in sample_data:
            sample_data[product_col] = 1

        sample = pd.DataFrame([sample_data])
    else:
        sample = pd.DataFrame(
            {
                "quantity": [quantity],
                "profit": [profit if profit is not None else 0],
                "region_East": [1 if region == "East" else 0],
                "region_North": [1 if region == "North" else 0],
                "region_South": [1 if region == "South" else 0],
                "region_West": [1 if region == "West" else 0],
                "product_Laptop": [1 if product == "Laptop" else 0],
                "product_Phone": [1 if product == "Phone" else 0],
                "product_Tablet": [1 if product == "Tablet" else 0],
            }
        )

    prediction = float(model.predict(sample)[0])

    if requires_profit:
        return (
            f"Predicted revenue for selling {quantity} {product}s in {region} "
            f"region with {profit} profit is {prediction:.2f}.{range_warning}"
        )

    return f"Predicted revenue for selling {quantity} {product}s in {region} region is {prediction:.2f}.{range_warning}"


def answer_question(question, df, model):
    q = question.lower().strip()

    sql_result = _run_sql_query(question, df)
    if sql_result is not None:
        return sql_result

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()

    prediction_intent = any(word in q for word in PREDICTION_WORDS)
    if prediction_intent:
        return _answer_prediction(question, model, df)

    if not numeric_cols:
        return "No numeric columns found for analysis."

    metric = _detect_metric(q, numeric_cols)
    dimension = _detect_dimension(q, cat_cols)
    filtered_df, matched_filters = _build_filtered_df(q, df, cat_cols)

    if filtered_df.empty:
        return "I couldn't find matching data for that filter."

    if any(word in q for word in RANK_HIGH_WORDS):
        if dimension:
            grouped = filtered_df.groupby(dimension)[metric].sum()
            if grouped.empty:
                return "No data available for ranking."
            return f"{grouped.idxmax()} has the highest {metric}: {_format_number(grouped.max())}"

        return f"Highest {metric} is {_format_number(filtered_df[metric].max())}"

    if any(word in q for word in RANK_LOW_WORDS):
        if dimension:
            grouped = filtered_df.groupby(dimension)[metric].sum()
            if grouped.empty:
                return "No data available for ranking."
            return f"{grouped.idxmin()} has the lowest {metric}: {_format_number(grouped.min())}"

        return f"Lowest {metric} is {_format_number(filtered_df[metric].min())}"

    if "total" in q or "sum" in q:
        return f"Total {metric} is {_format_number(filtered_df[metric].sum())}"

    if "average" in q or "mean" in q:
        return f"Average {metric} is {_format_number(filtered_df[metric].mean())}"

    if "count" in q or "how many" in q:
        if dimension:
            counts = filtered_df.groupby(dimension).size().sort_values(ascending=False)
            return counts.to_string()
        return f"Row count is {len(filtered_df)}"

    if matched_filters:
        labels = ", ".join(value for _, value in matched_filters)
        return f"{metric} for {labels} is {_format_number(filtered_df[metric].sum())}"

    if dimension:
        grouped = filtered_df.groupby(dimension)[metric].sum().sort_values(ascending=False)
        return grouped.to_string()

    return "Try asking with metric and context, or use SQL like: SELECT region, SUM(revenue) FROM sales GROUP BY region"
