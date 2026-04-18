# Retail Sales Forecasting & Inventory Optimization System

A complete, beginner-friendly and GitHub-ready data science project that forecasts retail sales and converts forecasts into practical inventory replenishment decisions using a virtual retail simulation and a Streamlit dashboard.

## A. Project Explanation

### Simple explanation
Retail stores need the right amount of stock. If they keep too little stock, products go out of stock and customers leave without buying. If they keep too much stock, money gets blocked in inventory and products may expire or become outdated.

This project predicts future sales for each product in each store and recommends safety stock, reorder point, EOQ, reorder status, and purchase quantity.

### Technical explanation
This is an end-to-end demand forecasting and inventory optimization pipeline at the `store_id x item_id x date` level. It simulates retail transactions, cleans stockout-censored demand, engineers lag/rolling/calendar features, trains a Random Forest demand forecasting model, applies Croston/SBA logic for intermittent demand, and converts forecasts into inventory policy outputs using safety stock, reorder point and EOQ formulas.

### Why this matters in retail
Companies like supermarkets, D-Mart, Reliance Retail, Amazon, Flipkart, Walmart and D2C brands use forecasting and replenishment systems to improve demand planning, reduce stockouts, reduce excess inventory, protect profit margins, improve service levels, and plan supplier orders.

### Complete workflow
```text
Historical or simulated retail sales data
-> Data quality checks
-> Cleaning and preprocessing
-> Exploratory data analysis
-> Feature engineering
-> Sales forecasting
-> Inventory optimization
-> Safety stock and reorder point calculation
-> Streamlit dashboard and reporting
```

## B. Tech Stack Options

| Option | Tools | Model Type | Difficulty | GPU Needed | Expected Outcome |
|---|---|---|---|---|---|
| A - easiest | Python, Pandas, Matplotlib, Streamlit | Moving Average / Linear Regression | Beginner | No | Basic forecast dashboard |
| B - intermediate | Python, Pandas, Scikit-learn, Plotly, Streamlit | Random Forest + Croston fallback | Beginner-to-intermediate | No | Strong GitHub proof project |
| C - advanced | XGBoost/LightGBM, Prophet/SARIMAX, MLflow, API | Hybrid forecasting and monitoring | Advanced | No for most cases | Production-style system |

## C. Selected Best Approach

This project uses Option B because it is realistic for a student, does not require GPU, is explainable in interviews, and creates strong visible proof quickly.

Selected stack:
- Python 3.11
- Pandas and NumPy
- Scikit-learn Random Forest Regressor
- Croston/SBA fallback for intermittent demand
- SciPy for service-level z-score
- Matplotlib and Seaborn for saved proof charts
- Plotly and Streamlit for dashboard
- CSV files for data and outputs

## D. Architecture

```text
Synthetic Retail Dataset
  - stores
  - products/SKUs
  - categories
  - promotions
  - stock levels
  - supplier lead times
        |
        v
Data Cleaning
  - duplicate checks
  - missing value checks
  - negative sales checks
  - stockout-censored row removal
        |
        v
Feature Engineering
  - day of week
  - month
  - week of year
  - lag_1, lag_7, lag_14
  - rolling mean and rolling standard deviation
        |
        v
Forecasting Engine
  - Random Forest for regular demand
  - Croston/SBA style fallback for intermittent demand
        |
        v
Inventory Optimizer
  - lead-time demand
  - safety stock
  - reorder point
  - EOQ
  - recommended order quantity
        |
        v
Streamlit Dashboard + CSV Outputs + GitHub Proof Assets
```

## E. Folder Structure

```text
Retail-Sales-Forecasting-Inventory-Optimization/
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── src/
│   ├── config.py
│   ├── data_simulation.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── modeling.py
│   ├── inventory.py
│   └── visualization.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── outputs/
├── images/
├── reports/
├── docs/
└── notebooks/
```

## F. Installation Steps

### Windows
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python --version
python -c "import streamlit, pandas, sklearn; print('Installation successful')"
```

### Mac / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python --version
python -c "import streamlit, pandas, sklearn; print('Installation successful')"
```

To generate `requirements.txt` after adding packages:
```bash
pip freeze > requirements.txt
```

## G. Full Code File-by-File

The project is fully implemented in these files:

| File | What it does |
|---|---|
| `src/data_simulation.py` | Creates realistic virtual retail sales data without private company access |
| `src/preprocessing.py` | Validates and cleans the dataset |
| `src/features.py` | Builds lag, rolling and calendar features |
| `src/modeling.py` | Trains the forecasting model and generates future forecasts |
| `src/inventory.py` | Calculates safety stock, reorder point, EOQ and order quantity |
| `src/visualization.py` | Saves proof charts for GitHub |
| `main.py` | Runs the complete project pipeline |
| `app.py` | Launches the Streamlit dashboard |

## H. Virtual Simulation Workflow

1. Create stores, cities and store clusters.
2. Create products, categories, brands, prices and costs.
3. Simulate daily demand for two years.
4. Add seasonality: weekday/weekend, yearly cycle, festive periods and summer demand.
5. Add promotion impact using discounts and campaigns.
6. Simulate stock on hand and stockout situations.
7. Clean the dataset and remove stockout-censored rows for cleaner demand modeling.
8. Engineer lag, rolling and calendar features.
9. Train the forecasting model.
10. Forecast the next 30 days for every SKU-store pair.
11. Calculate safety stock, reorder point and EOQ.
12. Show outputs in Streamlit and export CSV files.

## I. How to Run

Run the full pipeline:
```bash
python main.py --regenerate-data
```

Run the dashboard:
```bash
streamlit run app.py --server.port 5000
```

Expected terminal output:
```text
Retail Sales Forecasting & Inventory Optimization pipeline completed successfully.
Clean rows: ...
Feature rows: ...
Forecast rows: ...
Inventory recommendation rows: ...
Model metrics:
  - mae: ...
  - rmse: ...
  - r2_score: ...
Saved dashboard-ready outputs in: outputs
Saved proof charts in: images
```

Generated files:
- `data/raw/retail_sales_simulated.csv`
- `data/processed/retail_sales_cleaned.csv`
- `data/processed/retail_sales_features.csv`
- `models/random_forest_forecaster.joblib`
- `outputs/model_metrics.csv`
- `outputs/forecast_30_days.csv`
- `outputs/inventory_recommendations.csv`
- `outputs/business_summary.csv`
- `images/01_sales_trend.png`
- `images/02_category_sales.png`
- `images/03_actual_vs_predicted.png`
- `images/04_forecast_example.png`

## J. GitHub Upload Strategy

Best repository name:
```text
retail-sales-forecasting-inventory-optimization
```

Best repository description:
```text
End-to-end retail demand forecasting and inventory optimization system with synthetic data, ML forecasts, reorder logic and Streamlit dashboard.
```

Best GitHub topics:
```text
data-science, machine-learning, retail-analytics, demand-forecasting, inventory-optimization, streamlit, supply-chain, python, scikit-learn
```

Exact commands:
```bash
git init
git add .
git commit -m "Initial retail forecasting project structure"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/retail-sales-forecasting-inventory-optimization.git
git push -u origin main
```

Meaningful future commits:
```bash
git add .
git commit -m "Add synthetic retail sales simulation"
git commit -m "Add forecasting model and evaluation outputs"
git commit -m "Add inventory optimization recommendations"
git commit -m "Build Streamlit operations dashboard"
git commit -m "Add documentation screenshots and interview guide"
```

## K. README Content Strategy

A recruiter should understand this project in 60 seconds. Keep these visible:
- problem statement
- business value
- dashboard screenshots
- architecture
- how to run
- results
- inventory formulas
- future improvements
- interview explanation

## L. Commit Strategy

| Day | Work | Commit Message | Proof Asset |
|---|---|---|---|
| Day 1 | Project setup | `Create project structure and setup dependencies` | Folder screenshot |
| Day 2 | Synthetic dataset | `Add virtual retail sales simulation` | Dataset preview screenshot |
| Day 3 | Cleaning and EDA | `Add data validation and EDA outputs` | Missing values and sales chart |
| Day 4 | Feature engineering | `Add lag rolling and calendar features` | Feature CSV screenshot |
| Day 5 | Forecast model | `Train retail demand forecasting model` | Metrics screenshot |
| Day 6 | Inventory logic | `Add safety stock reorder point and EOQ logic` | Recommendation table screenshot |
| Day 7 | Dashboard | `Build Streamlit forecasting dashboard` | Dashboard screenshot/video |
| Day 8 | Documentation | `Add README proof assets and interview notes` | GitHub README screenshot |

## M. Screenshots / Proof Checklist

Save screenshots in `images/`:
- `dataset_preview.png`
- `data_quality_report.png`
- `01_sales_trend.png`
- `02_category_sales.png`
- `03_actual_vs_predicted.png`
- `04_forecast_example.png`
- `inventory_recommendations_table.png`
- `dashboard_overview.png`
- `dashboard_forecast_explorer.png`
- `dashboard_reorder_alerts.png`
- `github_repo_preview.png`
- `readme_preview.png`

Reference screenshots in README:
```markdown
![Sales Trend](images/01_sales_trend.png)
![Forecast Example](images/04_forecast_example.png)
```

## N. Resume / LinkedIn / Interview Presentation

### Resume bullet points
- Built an end-to-end retail demand forecasting and inventory optimization system using Python, Scikit-learn and Streamlit, forecasting SKU-store sales and generating reorder recommendations.
- Simulated two years of realistic retail transactions with promotions, seasonality, stockouts, lead times and stock-on-hand to solve the no-real-company-data constraint.
- Converted ML forecasts into business actions using safety stock, reorder point and EOQ calculations, reducing stockout risk through service-level based replenishment logic.

### LinkedIn project descriptions
1. Built a Retail Sales Forecasting & Inventory Optimization project that predicts future product demand and recommends reorder quantities using Python and Streamlit.
2. Created a virtual retail simulation with products, categories, stores, promotions, stockouts and lead times to demonstrate real-world analytics without private company data.
3. Developed a dashboard for planners to view sales trends, forecasts, reorder alerts and purchase order recommendations.

### Interview questions and answers
1. **What is the objective of the project?** To forecast future retail demand and recommend inventory replenishment decisions.
2. **What real-world problem does it solve?** Poor stock planning, stockouts, overstocking and inefficient working capital.
3. **What data did you use?** A virtual retail dataset with stores, SKUs, dates, sales, stock, prices, promotions and lead times.
4. **Why synthetic data?** Real company inventory data is private, so simulation lets students build realistic proof without company access.
5. **What model did you use?** Random Forest for regular demand and Croston/SBA-style fallback for intermittent demand.
6. **What are lag features?** Previous sales values used as predictors, such as yesterday and last week.
7. **How did you handle stockouts?** Stockout-censored rows are removed from training because actual demand may be higher than recorded sales.
8. **What is safety stock?** Extra inventory kept to protect against uncertainty in demand and supply.
9. **What is reorder point?** The inventory level at which a new order should be placed: lead-time demand plus safety stock.
10. **How can this be improved?** Add real data, external weather/event factors, multi-region forecasting, anomaly detection, monitoring and ERP integration.

### HR explanation
I built a dashboard that helps a retail store predict future product demand and decide how much stock to reorder. It helps avoid empty shelves and excess stock.

### Technical explanation
The system works at SKU-store-date granularity. It validates and cleans demand data, removes stockout-censored records, creates lag and rolling features, trains a regression model, applies intermittent demand fallback logic, and calculates replenishment policies using safety stock, ROP and EOQ formulas.

## O. Future Improvements

- multi-store forecasting
- product-level forecasting
- region-wise demand prediction
- promotional impact modeling
- price elasticity analysis
- weather/event-based demand forecasting
- real-time dashboard refresh
- automated replenishment recommendations
- ERP integration
- anomaly detection for unusual sales behavior
- MLflow tracking and model monitoring

## P. Troubleshooting

| Problem | Reason | Solution | Prevention |
|---|---|---|---|
| `streamlit: command not found` | Streamlit not installed | Run `pip install -r requirements.txt` | Use virtual environment |
| Dataset file missing | Pipeline not executed | Run `python main.py --regenerate-data` | Run pipeline before dashboard |
| Date parsing error | Date column is not valid | Ensure `date` uses YYYY-MM-DD format | Use `parse_dates=['date']` |
| Model training fails | Missing feature columns | Regenerate data and features | Do not delete columns manually |
| Forecast looks flat | Product has intermittent demand | Check forecast method column | Segment demand patterns |
| Inventory numbers look high | High service level or long lead time | Lower service level or review lead time | Validate assumptions |
| Plot not showing | Browser or Streamlit cache | Refresh and rerun dashboard | Clear Streamlit cache |
| Git push rejected | Remote has existing commits | Pull/rebase or create empty repo | Create a fresh repository |

## Results

After running the project, inspect:
- model accuracy in `outputs/model_metrics.csv`
- forecasts in `outputs/forecast_30_days.csv`
- reorder decisions in `outputs/inventory_recommendations.csv`
- proof charts in `images/`
- interactive dashboard in Streamlit

## Author

Add your name, LinkedIn profile and GitHub profile here before publishing.
