# Final Project Report
## Bangladesh Electricity Demand & Load Shedding Forecasting Using Machine Learning (2019–2026)

### 1. Introduction
This project uses the supplied daily Bangladesh electricity dataset to forecast national evening peak demand and estimate load-shedding risk from historical demand, weather, calendar and supply-constraint information.

### 2. Dataset Description
The supplied CSV contains **2,428 rows and 45 columns**, covering **2019-11-21 to 2026-08-03**. The project brief describes 2019–2026, but the actual file begins on 21 November 2019. It contains national demand/generation, four supply constraints, demand/supply/load for nine grid zones, Dhaka temperature, date and holiday information.

### 3. Data Preprocessing and EDA
- Parsed dates, sorted chronologically and checked duplicates.
- Found 0 exact duplicate rows and 647 missing cells in the raw file.
- Inserted 20 missing calendar dates to form a continuous daily index.
- Forward-filled operational predictor values; back-filled only leading startup gaps.
- **Did not impute the primary target variable**; records without an observed target are excluded from model fitting.
- Retained existing zero values unless supported evidence showed they were invalid.
- Calculated national load shedding by summing the nine regional `*_load` columns.

### 4. Feature Engineering
Created calendar and weekend features, cyclical day/month encodings, cooling-degree values above 30°C, total supply constraints, strictly shifted 1/7/14-day lags, and 7/14-day rolling means and standard deviations. Rolling features are based on shifted series to avoid same-day target leakage.

### 5. Chronological Split Strategy
No random shuffling was used:
- Training through 2024: 1,792 usable records.
- Validation year 2025: 354 usable records.
- Final fit after model selection: 2,146 records.
- 2026 holdout test through 3 August: 211 usable records.

Ridge alpha was tuned using `TimeSeriesSplit`. Models were compared on the 2025 validation year. The validation winner was refitted on training plus validation and evaluated on the 2026 holdout.

### 6. Model Development and Results
Compared Ridge Regression, Random Forest Regressor and Gradient Boosting Regressor. The selected model was **Ridge**.

2026 holdout regression results:
- MAE: **769.56 MW**
- RMSE: **1045.31 MW**
- MAPE: **5.81%**
- R²: **0.808**

Peak-summer diagnostic (April–August 2026, Dhaka maximum temperature above 34°C): 33 qualifying days; MAE **757.96 MW**, RMSE **864.71 MW**, MAPE **4.70%**.

### 7. Load-Shedding Risk Classification
National load shedding was calculated as the sum of the nine zone load columns. High risk is defined as load shedding above the 75th percentile of the training/validation period (threshold **69.0 MW**). 2026 test metrics:
- Accuracy: **0.597**
- Precision: **0.903**
- Recall: **0.255**
- F1-score: **0.397**

Recall is limited, meaning the classifier misses a substantial number of high-risk days. Treat this output as an experimental indicator, not an operational warning.

### 8. Flask Web Application
The included Flask app loads the saved models from `artifacts/`. Its browser form accepts target date, holiday category, Dhaka temperature, morning generation forecast, four supply-constraint values and historical demand lags. The `/predict` route returns estimated evening peak demand and a load-shedding risk label.

### 9. Conclusion and Limitations
The project implements a reproducible time-series forecasting workflow. Ridge Regression achieved the reported 2026 holdout metrics. The secondary classifier needs improvement, especially recall. The provided dataset begins on 21 November 2019 rather than January 2019. The Flask interface is a local academic demonstration, not a live BPDB feed; predictions depend on user-entered scenarios and are not official forecasts.

### 10. Future Work
1. Add more complete historical records if available.
2. Improve load-shedding risk recall and evaluate class-imbalance strategies.
3. Extend forecasting to each of the nine grid zones.
4. Add SHAP explanations and more detailed summer diagnostics.
5. Connect to verified live data only if an authorized data source becomes available.

**Reproducibility:** Install `requirements.txt`, run `python src/train.py`, then `python app.py`.
