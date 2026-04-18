# Troubleshooting

Installation errors: activate your environment and run pip install -r requirements.txt.

Dataset missing: run python main.py --regenerate-data.

Date parsing issues: keep dates in YYYY-MM-DD format and use parse_dates=["date"].

Model training issues: regenerate the data and do not manually delete required columns.

Inventory calculations look high: review lead time, service level, ordering cost and current stock assumptions.

Dashboard not refreshing: click Regenerate simulation and retrain, or restart Streamlit.
