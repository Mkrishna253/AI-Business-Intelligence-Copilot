# AI Business Intelligence Copilot

## Project Overview

AI Business Intelligence Copilot is a Python-based analytics assistant that helps users:

- explore business data with EDA,
- ask natural language and SQL-style questions,
- generate insights by region and product,
- predict revenue for new business scenarios.

The system simulates an AI-powered business analyst that combines business analytics, data exploration, and machine learning in one workflow.

## Features

- Automated business insight generation (total revenue, average revenue, top region, top product)
- Natural language question answering with metric and filter understanding
- SQL-style query support using read-only SELECT statements
- Dashboard/API mode for visual reports and live query testing via FastAPI
- Revenue prediction for what-if scenarios (quantity, region, product)
- EDA report generation with:
  - dataset summary,
  - pattern detection,
  - outlier detection,
  - saved visual charts
- Leakage-risk detection before training
- Leakage-safe feature engineering (high-correlation risk features removed)
- Model comparison and automatic selection (Random Forest vs Linear Regression)
- Prediction reliability warning when requested quantity is outside observed range

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- SQLite (in-memory for SQL-style query execution)

## Project Structure

- main.py: Application entry point and interactive question loop
- data_pipeline.py: Dataset loading
- feature_engineering.py: Feature generation and leakage-risk handling
- train_model.py: Model training, evaluation, CV, and model selection
- ai_copilot.py: Natural language + SQL query answering and prediction logic
- insight_engine.py: Business insight generation
- eda_analysis.py: EDA report and visualization generation
- data.csv: Input business dataset

## Setup and Run

1. Install dependencies:

  pip install pandas numpy scikit-learn matplotlib joblib

2. Clean data (recommended before running):

  python data_clean.py

3. Run the project (CLI mode):

  python main.py

4. Run API server (FastAPI mode):

  python deploy_server.py

  This mode powers dashboard/API usage: visual report endpoints, health check, and question/query execution.

5. Equivalent Uvicorn command:

  python -m uvicorn deploy_server:app --host 0.0.0.0 --port 3000

6. Optional: run EDA only:

  python eda_analysis.py

7. API test URLs (when server is running):

  /health
  /ask?q=what%20is%20highest%20revenue%20product
  /docs

## How It Works

1. Load data from data.csv
2. Optionally run EDA and generate charts/report
3. Detect leakage-risk features
4. Build ML features with leakage-safe preprocessing
5. Train and compare models, then auto-select the better model
6. Answer business questions in natural language or SQL style
7. Predict revenue for user-defined scenarios

## Example Questions

Natural language analytics:

- Which product has the highest revenue?
- What is the top quantity product in West?
- Total revenue
- Average profit in North

Prediction:

- If we sell 40 laptops in west what revenue can we expect?
- Predict revenue for 25 phones in north
- Forecast revenue for 30 tablets in south

SQL-style:

- SELECT region, SUM(revenue) AS total_revenue FROM sales GROUP BY region ORDER BY total_revenue DESC;
- SELECT product, AVG(revenue) AS avg_revenue FROM sales GROUP BY product ORDER BY avg_revenue DESC;

## Outputs Generated

- revenue_model.pkl: Trained selected model
- eda_report.txt: Text summary of EDA
- eda_outputs/:
  - revenue_by_region.png
  - revenue_by_product.png
  - correlation_heatmap.png
  - revenue_trend.png
  - numeric_boxplot.png

## Notes

- The dataset is small, so cross-validation variance can be high.
- Leakage-risk detection helps avoid unrealistically optimistic performance.
- Out-of-range quantity warnings improve prediction reliability for demos.
