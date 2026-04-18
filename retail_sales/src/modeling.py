from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.features import LAGS, WINDOWS, add_time_features

TARGET_COLUMN = "qty_sold"
CATEGORICAL_FEATURES = ["store_id", "item_id", "category", "brand", "city", "cluster"]
NUMERIC_FEATURES = ["footfall_index", "shelf_life_days", "price", "unit_cost", "holding_cost_rate", "ordering_cost", "supplier_lead_time_days", "on_promo", "discount_pct", "campaign_flag", "holiday_flag", "stock_on_hand", "dow", "week", "month", "day_of_year", "is_weekend", "lag_1", "lag_7", "lag_14", "rollmean_7", "rollstd_7", "rollmean_14", "rollstd_14", "rollmean_28", "rollstd_28"]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def build_model_pipeline() -> Pipeline:
    numeric_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    categorical_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    preprocessor = ColumnTransformer(transformers=[("numeric", numeric_pipeline, NUMERIC_FEATURES), ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)])
    model = RandomForestRegressor(n_estimators=80, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=-1)
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def train_forecasting_model(feature_df: pd.DataFrame, model_path) -> tuple[dict, pd.DataFrame]:
    df = feature_df.copy()
    cutoff_date = df["date"].quantile(0.80)
    train_df = df[df["date"] <= cutoff_date].copy()
    test_df = df[df["date"] > cutoff_date].copy()
    if test_df.empty:
        raise ValueError("Test dataset is empty. Add more history or reduce lag windows.")
    model = build_model_pipeline()
    model.fit(train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN])
    predictions = np.maximum(0, model.predict(test_df[FEATURE_COLUMNS]))
    mae = mean_absolute_error(test_df[TARGET_COLUMN], predictions)
    rmse = float(np.sqrt(mean_squared_error(test_df[TARGET_COLUMN], predictions)))
    r2 = r2_score(test_df[TARGET_COLUMN], predictions)
    residual_std = float(np.std(test_df[TARGET_COLUMN].to_numpy() - predictions))
    actual_vs_predicted = test_df[["date", "store_id", "item_id", "product_name", "category", TARGET_COLUMN]].copy()
    actual_vs_predicted["predicted_qty_sold"] = predictions.round(2)
    actual_vs_predicted["absolute_error"] = (actual_vs_predicted[TARGET_COLUMN] - actual_vs_predicted["predicted_qty_sold"]).abs()
    bundle = {"model": model, "feature_columns": FEATURE_COLUMNS, "metrics": {"mae": float(mae), "rmse": rmse, "r2_score": float(r2), "residual_std": residual_std}}
    joblib.dump(bundle, model_path)
    return bundle, actual_vs_predicted


def seasonal_naive_forecast(history: pd.Series, horizon: int) -> np.ndarray:
    values = history.to_numpy()
    if len(values) == 0:
        return np.zeros(horizon)
    return np.maximum(0, np.array([values[-7 + (step % 7)] if len(values) >= 7 else values.mean() for step in range(horizon)]))


def croston_forecast(y: pd.Series, alpha: float = 0.1, horizon: int = 30, sba: bool = True) -> np.ndarray:
    demand = np.asarray(y, dtype=float)
    positive_indices = np.flatnonzero(demand > 0)
    if len(positive_indices) == 0:
        return np.zeros(horizon)
    positive_demand = demand[positive_indices]
    intervals = np.diff(np.r_[-1, positive_indices])
    demand_hat = positive_demand[0]
    interval_hat = intervals[0] if intervals[0] > 0 else 1
    for value in positive_demand[1:]:
        demand_hat = alpha * value + (1 - alpha) * demand_hat
    for interval in intervals[1:]:
        interval_hat = alpha * interval + (1 - alpha) * interval_hat
    base = demand_hat / max(interval_hat, 1)
    if sba:
        base *= 1 - alpha / 2
    return np.maximum(0, np.full(horizon, base))


def _future_row_from_history(history_df: pd.DataFrame, future_date: pd.Timestamp, rolling_history: list[float]) -> dict:
    latest = history_df.sort_values("date").iloc[-1].to_dict()
    row = {column: latest.get(column) for column in CATEGORICAL_FEATURES + ["footfall_index", "shelf_life_days", "price", "unit_cost", "holding_cost_rate", "ordering_cost", "supplier_lead_time_days", "stock_on_hand"]}
    future = add_time_features(pd.DataFrame([{"date": future_date}])).iloc[0]
    row.update({"date": future_date, "on_promo": 0, "discount_pct": 0.0, "campaign_flag": 0, "holiday_flag": int((future_date.month, future_date.day) in [(1, 26), (8, 15), (10, 2), (12, 25)]), "dow": int(future["dow"]), "week": int(future["week"]), "month": int(future["month"]), "day_of_year": int(future["day_of_year"]), "is_weekend": int(future["is_weekend"])} )
    history_series = pd.Series(rolling_history, dtype=float)
    for lag in LAGS:
        row[f"lag_{lag}"] = float(history_series.iloc[-lag]) if len(history_series) >= lag else float(history_series.mean())
    for window in WINDOWS:
        recent = history_series.tail(window)
        row[f"rollmean_{window}"] = float(recent.mean())
        row[f"rollstd_{window}"] = float(recent.std(ddof=0)) if len(recent) > 1 else 0.0
    return row


def forecast_sku_store(model_bundle: dict, history_df: pd.DataFrame, horizon: int = 30) -> pd.DataFrame:
    history_df = history_df.sort_values("date").copy()
    zero_share = float((history_df[TARGET_COLUMN] == 0).mean())
    future_dates = pd.date_range(pd.to_datetime(history_df["date"].max()) + pd.Timedelta(days=1), periods=horizon, freq="D")
    if zero_share >= 0.35:
        forecast_values = croston_forecast(history_df[TARGET_COLUMN], horizon=horizon)
        method = "Croston/SBA intermittent demand"
    else:
        rolling_history = history_df[TARGET_COLUMN].astype(float).tolist()
        model = model_bundle["model"]
        values = []
        for future_date in future_dates:
            row_df = pd.DataFrame([_future_row_from_history(history_df, future_date, rolling_history)])
            prediction = float(np.maximum(0, model.predict(row_df[FEATURE_COLUMNS])[0]))
            values.append(prediction)
            rolling_history.append(prediction)
        forecast_values = np.maximum(0, 0.85 * np.array(values) + 0.15 * seasonal_naive_forecast(history_df[TARGET_COLUMN], horizon))
        method = "Random Forest + seasonal naive blend"
    latest = history_df.iloc[-1]
    return pd.DataFrame({"date": future_dates, "store_id": latest["store_id"], "store_name": latest["store_name"], "item_id": latest["item_id"], "product_name": latest["product_name"], "category": latest["category"], "brand": latest["brand"], "forecast_qty_sold": np.maximum(0, forecast_values).round(2), "forecast_method": method})


def generate_all_forecasts(model_bundle: dict, clean_df: pd.DataFrame, horizon: int = 30) -> pd.DataFrame:
    return pd.concat([forecast_sku_store(model_bundle, group, horizon=horizon) for _, group in clean_df.groupby(["store_id", "item_id"])], ignore_index=True)
