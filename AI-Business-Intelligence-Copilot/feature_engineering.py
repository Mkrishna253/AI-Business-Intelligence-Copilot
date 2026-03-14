import pandas as pd


def detect_leakage_risk(df, target_col="revenue", corr_threshold=0.9):

    report = {
        "target": target_col,
        "correlation_threshold": corr_threshold,
        "risky_features": [],
    }

    if target_col not in df.columns:
        return report

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    candidate_cols = [col for col in numeric_cols if col != target_col]

    for col in candidate_cols:
        corr = df[col].corr(df[target_col])
        if pd.notna(corr) and abs(corr) >= corr_threshold:
            report["risky_features"].append(
                {"feature": col, "correlation_with_target": float(corr)}
            )

    return report

def feature_engineering(df, target_col="revenue", drop_leakage=True, corr_threshold=0.9):

    base_features = ["quantity", "profit", "region", "product"]
    selected_features = [col for col in base_features if col in df.columns]

    if drop_leakage and target_col in df.columns:
        leakage_report = detect_leakage_risk(
            df, target_col=target_col, corr_threshold=corr_threshold
        )
        risky = {item["feature"] for item in leakage_report["risky_features"]}
        selected_features = [col for col in selected_features if col not in risky]
        if risky:
            print(f"\nFeature Engineering: removed leakage-risk features: {sorted(risky)}")

    X = df[selected_features]

    categorical_cols = [col for col in ["region", "product"] if col in X.columns]
    if categorical_cols:
        X = pd.get_dummies(X, columns=categorical_cols)

    y = df[target_col]

    return X, y