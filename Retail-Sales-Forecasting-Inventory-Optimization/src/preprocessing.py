import pandas as pd

REQUIRED_COLUMNS = {"store_id", "item_id", "date", "qty_sold"}


def validate_dataset(df: pd.DataFrame) -> dict:
    missing_required = sorted(REQUIRED_COLUMNS.difference(df.columns))
    if missing_required:
        raise ValueError(f"Dataset is missing required columns: {missing_required}")
    return {
        "rows": int(len(df)),
        "duplicates_store_item_date": int(df.duplicated(["store_id", "item_id", "date"]).sum()),
        "missing_qty_sold": int(df["qty_sold"].isna().sum()),
        "negative_qty_sold": int((df["qty_sold"] < 0).sum()),
        "stockout_rows": int(df.get("stockout_flag", pd.Series(0, index=df.index)).sum()),
    }


def clean_retail_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(["store_id", "item_id", "date"], keep="last")
    df = df[df["qty_sold"].notna()]
    df = df[df["qty_sold"] >= 0]
    for column in ["on_promo", "discount_pct", "campaign_flag", "holiday_flag", "stockout_flag"]:
        if column in df.columns:
            df[column] = df[column].fillna(0)
    for column in ["price", "unit_cost", "stock_on_hand", "supplier_lead_time_days", "holding_cost_rate", "ordering_cost"]:
        if column in df.columns:
            df[column] = df.groupby(["store_id", "item_id"])[column].transform(lambda s: s.ffill().bfill())
            df[column] = df[column].fillna(df[column].median())
    if "stockout_flag" in df.columns:
        df = df[df["stockout_flag"] == 0].copy()
    return df.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)


def build_quality_report(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> pd.DataFrame:
    raw_checks = validate_dataset(raw_df)
    clean_checks = validate_dataset(clean_df)
    rows = [{"metric": metric, "raw_value": raw_checks[metric], "clean_value": clean_checks.get(metric)} for metric in raw_checks]
    rows.append({"metric": "rows_removed", "raw_value": None, "clean_value": int(len(raw_df) - len(clean_df))})
    return pd.DataFrame(rows)
