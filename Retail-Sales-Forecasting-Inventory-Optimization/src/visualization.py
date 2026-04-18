import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import IMAGE_DIR


def save_sales_trend_chart(df: pd.DataFrame) -> None:
    daily = df.groupby("date", as_index=False)["qty_sold"].sum()
    plt.figure(figsize=(12, 5))
    sns.lineplot(data=daily, x="date", y="qty_sold", color="#1f77b4")
    plt.title("Total Daily Retail Sales Trend")
    plt.xlabel("Date")
    plt.ylabel("Units Sold")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "01_sales_trend.png", dpi=160)
    plt.close()


def save_category_sales_chart(df: pd.DataFrame) -> None:
    category = df.groupby("category", as_index=False)["qty_sold"].sum().sort_values("qty_sold", ascending=False)
    plt.figure(figsize=(10, 5))
    sns.barplot(data=category, x="qty_sold", y="category", palette="viridis", hue="category", legend=False)
    plt.title("Category-wise Total Units Sold")
    plt.xlabel("Units Sold")
    plt.ylabel("Category")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "02_category_sales.png", dpi=160)
    plt.close()


def save_actual_vs_predicted_chart(actual_vs_predicted: pd.DataFrame) -> None:
    sample = actual_vs_predicted.sort_values("date").tail(500)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=sample, x="qty_sold", y="predicted_qty_sold", hue="category", alpha=0.7)
    max_value = max(sample["qty_sold"].max(), sample["predicted_qty_sold"].max())
    plt.plot([0, max_value], [0, max_value], linestyle="--", color="black", linewidth=1)
    plt.title("Actual vs Predicted Sales")
    plt.xlabel("Actual Units Sold")
    plt.ylabel("Predicted Units Sold")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "03_actual_vs_predicted.png", dpi=160)
    plt.close()


def save_forecast_chart(clean_df: pd.DataFrame, forecast_df: pd.DataFrame) -> None:
    store_id, item_id = clean_df.groupby(["store_id", "item_id"])["qty_sold"].sum().idxmax()
    history = clean_df[(clean_df["store_id"] == store_id) & (clean_df["item_id"] == item_id)].tail(120)
    forecast = forecast_df[(forecast_df["store_id"] == store_id) & (forecast_df["item_id"] == item_id)]
    plt.figure(figsize=(12, 5))
    sns.lineplot(data=history, x="date", y="qty_sold", label="Historical sales")
    sns.lineplot(data=forecast, x="date", y="forecast_qty_sold", label="30-day forecast")
    plt.title(f"Forecast Example: {history.iloc[-1]['product_name']} at {store_id}")
    plt.xlabel("Date")
    plt.ylabel("Units")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "04_forecast_example.png", dpi=160)
    plt.close()


def save_all_charts(clean_df: pd.DataFrame, actual_vs_predicted: pd.DataFrame, forecast_df: pd.DataFrame) -> None:
    save_sales_trend_chart(clean_df)
    save_category_sales_chart(clean_df)
    save_actual_vs_predicted_chart(actual_vs_predicted)
    save_forecast_chart(clean_df, forecast_df)
