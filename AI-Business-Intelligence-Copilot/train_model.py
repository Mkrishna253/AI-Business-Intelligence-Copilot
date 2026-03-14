from sklearn.model_selection import train_test_split, cross_validate, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import joblib


def _evaluate_model(model, X_train, X_test, y_train, y_test, X_all, y_all):

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_mae = mean_absolute_error(y_train, train_predictions)
    train_mse = mean_squared_error(y_train, train_predictions)
    train_rmse = np.sqrt(train_mse)
    train_r2 = r2_score(y_train, train_predictions)

    test_mae = mean_absolute_error(y_test, test_predictions)
    test_mse = mean_squared_error(y_test, test_predictions)
    test_rmse = np.sqrt(test_mse)
    test_r2 = r2_score(y_test, test_predictions)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_validate(
        model,
        X_all,
        y_all,
        cv=cv,
        scoring={"r2": "r2", "mae": "neg_mean_absolute_error"},
        n_jobs=-1,
    )

    cv_r2_mean = np.mean(cv_scores["test_r2"])
    cv_r2_std = np.std(cv_scores["test_r2"])
    cv_mae_mean = -np.mean(cv_scores["test_mae"])
    cv_mae_std = np.std(-cv_scores["test_mae"])

    return {
        "model": model,
        "train_mae": train_mae,
        "train_mse": train_mse,
        "train_rmse": train_rmse,
        "train_r2": train_r2,
        "test_mae": test_mae,
        "test_mse": test_mse,
        "test_rmse": test_rmse,
        "test_r2": test_r2,
        "cv_r2_mean": cv_r2_mean,
        "cv_r2_std": cv_r2_std,
        "cv_mae_mean": cv_mae_mean,
        "cv_mae_std": cv_mae_std,
    }


def train_model(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    rf_model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )
    lr_model = LinearRegression()

    rf_metrics = _evaluate_model(rf_model, X_train, X_test, y_train, y_test, X, y)
    lr_metrics = _evaluate_model(lr_model, X_train, X_test, y_train, y_test, X, y)

    if rf_metrics["cv_mae_mean"] <= lr_metrics["cv_mae_mean"]:
        selected_name = "RandomForestRegressor"
        selected = rf_metrics
    else:
        selected_name = "LinearRegression"
        selected = lr_metrics

    model = selected["model"]
    model._model_name = selected_name

    print("\nModel Comparison")
    print("----------------------")
    print(
        "RandomForestRegressor -> "
        f"CV MAE: {rf_metrics['cv_mae_mean']:.4f}, CV R2: {rf_metrics['cv_r2_mean']:.4f}"
    )
    print(
        "LinearRegression      -> "
        f"CV MAE: {lr_metrics['cv_mae_mean']:.4f}, CV R2: {lr_metrics['cv_r2_mean']:.4f}"
    )
    print("Selected Model:", selected_name)

    print("\nModel Evaluation")
    print("----------------------")
    print("Train MAE :", selected["train_mae"])
    print("Train MSE :", selected["train_mse"])
    print("Train RMSE:", selected["train_rmse"])
    print("Train R2 Score:", selected["train_r2"])
    print("\nTest MAE :", selected["test_mae"])
    print("Test MSE :", selected["test_mse"])
    print("Test RMSE:", selected["test_rmse"])
    print("Test R2 Score:", selected["test_r2"])

    print("\nCross-Validation (5-Fold)")
    print("----------------------")
    print("CV R2 Mean :", selected["cv_r2_mean"])
    print("CV R2 Std  :", selected["cv_r2_std"])
    print("CV MAE Mean:", selected["cv_mae_mean"])
    print("CV MAE Std :", selected["cv_mae_std"])

    r2_gap = selected["train_r2"] - selected["test_r2"]
    print("\nGeneralization Check")
    print("----------------------")
    print("Train-Test R2 Gap:", r2_gap)
    if r2_gap > 0.1:
        print("Status: Potential overfitting detected.")
    else:
        print("Status: No strong overfitting signal on current split.")

    if selected["cv_r2_std"] > 0.15:
        print("Reliability Note: High CV variance; predictions may be unstable for unseen scenarios.")

    print("\nFeature Importance")
    print("----------------------")

    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
        for name, score in zip(X.columns, importance):
            print(name, score)
    elif hasattr(model, "coef_"):
        coefs = np.abs(model.coef_)
        order = np.argsort(coefs)[::-1]
        for idx in order:
            print(X.columns[idx], coefs[idx])

    joblib.dump(model, "revenue_model.pkl")

    return model