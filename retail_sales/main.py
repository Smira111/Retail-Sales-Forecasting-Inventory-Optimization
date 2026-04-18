import argparse

import pandas as pd

from src.config import BUSINESS_SUMMARY_PATH, CLEAN_DATA_PATH, FEATURE_DATA_PATH, FORECAST_HORIZON_DAYS, FORECAST_PATH, IMAGE_DIR, METRICS_PATH, MODEL_PATH, OUTPUT_DIR, RAW_DATA_PATH, RECOMMENDATIONS_PATH, ensure_directories
from src.data_simulation import generate_retail_sales_data
from src.features import create_model_features, zero_demand_summary
from src.inventory import build_inventory_recommendations
from src.modeling import generate_all_forecasts, train_forecasting_model
from src.preprocessing import build_quality_report, clean_retail_data, validate_dataset
from src.visualization import save_all_charts


def run_pipeline(regenerate_data: bool = False) -> dict:
    ensure_directories()
    if regenerate_data or not RAW_DATA_PATH.exists():
        raw_df = generate_retail_sales_data()
        raw_df.to_csv(RAW_DATA_PATH, index=False)
    else:
        raw_df = pd.read_csv(RAW_DATA_PATH, parse_dates=["date"])
    raw_quality = validate_dataset(raw_df)
    clean_df = clean_retail_data(raw_df)
    clean_df.to_csv(CLEAN_DATA_PATH, index=False)
    build_quality_report(raw_df, clean_df).to_csv(OUTPUT_DIR / "data_quality_report.csv", index=False)
    feature_df = create_model_features(clean_df)
    feature_df.to_csv(FEATURE_DATA_PATH, index=False)
    model_bundle, actual_vs_predicted = train_forecasting_model(feature_df, MODEL_PATH)
    pd.DataFrame([model_bundle["metrics"]]).to_csv(METRICS_PATH, index=False)
    actual_vs_predicted.to_csv(OUTPUT_DIR / "actual_vs_predicted.csv", index=False)
    zero_demand_summary(clean_df).to_csv(OUTPUT_DIR / "zero_demand_summary.csv", index=False)
    forecast_df = generate_all_forecasts(model_bundle, clean_df, horizon=FORECAST_HORIZON_DAYS)
    forecast_df.to_csv(FORECAST_PATH, index=False)
    recommendations_df = build_inventory_recommendations(clean_df, forecast_df, residual_std=model_bundle["metrics"]["residual_std"], service_level=0.95)
    recommendations_df.to_csv(RECOMMENDATIONS_PATH, index=False)
    business_summary = pd.DataFrame([
        {"metric": "Total historical sales units", "value": round(float(clean_df["qty_sold"].sum()), 2)},
        {"metric": "Forecast horizon days", "value": FORECAST_HORIZON_DAYS},
        {"metric": "Forecasted next-period units", "value": round(float(forecast_df["forecast_qty_sold"].sum()), 2)},
        {"metric": "Items requiring reorder", "value": int((recommendations_df["risk_status"] == "Reorder Now").sum())},
        {"metric": "Model MAE", "value": round(model_bundle["metrics"]["mae"], 2)},
        {"metric": "Model RMSE", "value": round(model_bundle["metrics"]["rmse"], 2)},
        {"metric": "Model R2 score", "value": round(model_bundle["metrics"]["r2_score"], 3)},
    ])
    business_summary.to_csv(BUSINESS_SUMMARY_PATH, index=False)
    save_all_charts(clean_df, actual_vs_predicted, forecast_df)
    return {"raw_quality": raw_quality, "clean_rows": len(clean_df), "feature_rows": len(feature_df), "metrics": model_bundle["metrics"], "forecast_rows": len(forecast_df), "recommendation_rows": len(recommendations_df)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Retail Sales Forecasting and Inventory Optimization pipeline")
    parser.add_argument("--regenerate-data", action="store_true", help="Regenerate the synthetic retail dataset")
    args = parser.parse_args()
    result = run_pipeline(regenerate_data=args.regenerate_data)
    print("Retail Sales Forecasting & Inventory Optimization pipeline completed successfully.")
    print(f"Clean rows: {result['clean_rows']}")
    print(f"Feature rows: {result['feature_rows']}")
    print(f"Forecast rows: {result['forecast_rows']}")
    print(f"Inventory recommendation rows: {result['recommendation_rows']}")
    print("Model metrics:")
    for metric, value in result["metrics"].items():
        print(f"  - {metric}: {value:.4f}")
    print(f"Saved dashboard-ready outputs in: {OUTPUT_DIR}")
    print(f"Saved proof charts in: {IMAGE_DIR}")


if __name__ == "__main__":
    main()
