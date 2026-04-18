import pandas as pd

LAGS = (1, 7, 14)
WINDOWS = (7, 14, 28)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["dow"] = df["date"].dt.dayofweek
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    return df


def make_lag_features(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sort_values("date").copy()
    for lag in LAGS:
        group[f"lag_{lag}"] = group["qty_sold"].shift(lag)
    for window in WINDOWS:
        shifted = group["qty_sold"].shift(1)
        group[f"rollmean_{window}"] = shifted.rolling(window).mean()
        group[f"rollstd_{window}"] = shifted.rolling(window).std()
    return group


def create_model_features(df: pd.DataFrame, drop_na: bool = True) -> pd.DataFrame:
    df = add_time_features(df)
    df = pd.concat(
        [make_lag_features(group) for _, group in df.groupby(["store_id", "item_id"], group_keys=False)],
        ignore_index=True,
    )
    if drop_na:
        df = df.dropna().copy()
    return df.reset_index(drop=True)


def zero_demand_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = df.groupby(["store_id", "item_id", "product_name", "category"])["qty_sold"].apply(lambda s: float((s == 0).mean())).reset_index(name="zero_demand_share")
    summary["demand_type"] = summary["zero_demand_share"].apply(lambda v: "Intermittent" if v >= 0.35 else "Regular")
    return summary.sort_values("zero_demand_share", ascending=False)
