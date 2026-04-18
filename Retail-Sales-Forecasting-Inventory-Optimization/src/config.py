from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
IMAGE_DIR = PROJECT_ROOT / "images"
REPORT_DIR = PROJECT_ROOT / "reports"
RAW_DATA_PATH = RAW_DATA_DIR / "retail_sales_simulated.csv"
CLEAN_DATA_PATH = PROCESSED_DATA_DIR / "retail_sales_cleaned.csv"
FEATURE_DATA_PATH = PROCESSED_DATA_DIR / "retail_sales_features.csv"
MODEL_PATH = MODEL_DIR / "random_forest_forecaster.joblib"
METRICS_PATH = OUTPUT_DIR / "model_metrics.csv"
FORECAST_PATH = OUTPUT_DIR / "forecast_30_days.csv"
RECOMMENDATIONS_PATH = OUTPUT_DIR / "inventory_recommendations.csv"
BUSINESS_SUMMARY_PATH = OUTPUT_DIR / "business_summary.csv"
FORECAST_HORIZON_DAYS = 30
RANDOM_SEED = 42


def ensure_directories() -> None:
    for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODEL_DIR, OUTPUT_DIR, IMAGE_DIR, REPORT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
