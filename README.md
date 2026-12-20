# Bangladesh Electricity Demand & Load Shedding Forecasting (2019–2026)

A reproducible university machine-learning project using the supplied daily Bangladesh electricity dataset. It includes data audit/cleaning, time-series features, model comparison, saved model artifacts, a Flask prediction interface, notebooks, and reports.

## Dataset facts observed from the supplied file

- 2,428 raw daily records and 45 columns.
- Raw date range: **2019-11-21 to 2026-08-03**. The supplied file does not contain January–October 2019, despite the broad project brief describing a 2019–2026 dataset.
- 20 calendar dates are absent inside the raw date range; the preprocessing step inserts them into a continuous daily index.
- 647 raw missing cells; no exact duplicate rows were found.
- Missing numeric operational values are forward-filled; only leading values are back-filled. Existing zero values are retained rather than automatically treated as errors.

## Project structure

```text
Bangladesh_Electricity_Forecasting_Project/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── raw/                 # Original CSV + dataset documentation
│   └── processed/           # Generated cleaned daily CSV
├── artifacts/
│   ├── load_forecast_model.joblib
│   ├── load_shedding_risk_model.joblib
│   ├── feature_columns.json
│   └── risk_threshold.json
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_modeling.ipynb
├── src/
│   ├── features.py
│   └── train.py
├── templates/index.html
├── static/style.css
└── reports/                 # Metrics, audit, predictions and charts
```

## Setup on Windows / VS Code

1. Extract the ZIP file.
2. Open the extracted `Bangladesh_Electricity_Forecasting_Project` folder in VS Code.
3. Open Terminal → New Terminal.
4. Create a virtual environment:

   ```bash
   py -m venv venv
   ```

5. Activate it:

   ```bash
   .\\venv\\Scripts\\activate
   ```

6. Install packages:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

7. Train models and regenerate all artifacts/reports:

   ```bash
   python src/train.py
   ```

8. Start the web application:

   ```bash
   python app.py
   ```

9. Open `http://127.0.0.1:5000` in your browser and enter scenario inputs.

## Modeling methodology

- Primary target: `Max. Demand at eve. peak (Generation end)` (MW).
- Secondary target: total national load shedding, calculated as the sum of the nine regional `*_load` columns. A Random Forest classifier labels high-risk days using the 75th percentile of the training-period load-shedding total.
- Chronological split: training through 2024, validation = 2025, holdout test = 2026-01-01 through 2026-08-03. No random shuffle is used.
- Ridge alpha is tuned with `TimeSeriesSplit` on training data.
- Models compared: Ridge Regression, Random Forest Regressor, Gradient Boosting Regressor. The validation winner is refitted on train + validation and evaluated once on the 2026 holdout.
- Day-ahead features use weather, holiday category, morning generation forecast, supply constraints, and strictly shifted historical lags/rolling statistics. Same-day actual evening generation is not used as a predictor.

## Results from the supplied dataset

The current run selected **Ridge Regression** using the 2025 validation period. On the 2026 holdout (215 usable days), the generated report recorded:

- MAE: **769.56 MW**
- RMSE: **1,045.31 MW**
- MAPE: **5.81%**
- R²: **0.808**

See `reports/model_comparison.csv`, `reports/data_audit.json`, and `reports/test_predictions.csv`. Results can change if the dataset or code is changed; rerun `python src/train.py` to reproduce.

## Important limitations / academic honesty

- The available raw dataset starts on 21 November 2019, not 1 January 2019.
- The Flask form accepts scenario values supplied by the user. It is a demonstration interface, not a live BPDB data feed or an official electricity forecast.
- The load-shedding risk label is a statistical threshold-based label, not a government-defined severity category.
- The data brief requests peak-summer error analysis and SHAP as possible diagnostics. This package includes holdout metrics, actual-vs-predicted and feature coefficient/importance outputs; a separate SHAP explanation has not been claimed.
- For a strong viva, understand the target, leakage prevention, chronological split, evaluation metrics, and limitations. Do not claim that the app is connected to live grid data.

## Suggested live demo scenarios

1. Normal winter/spring day: moderate temperature and low constraints.
2. Summer heatwave: temperature above 34°C with higher lagged demand.
3. Supply constraint day: larger gas limitation and maintenance values.

Change only plausible scenario inputs and explain that outputs are model estimates based on the supplied historical training data.

## Secondary classifier performance note

The current 2026 test classification metrics are in `reports/load_shedding_risk_metrics.json`. Recall is low in this run, so the risk label is experimental and should not be presented as a dependable warning. Peak-summer metrics for the specified >34°C April–August subset are in `reports/peak_summer_metrics.json`.
