# Bangladesh Electricity Demand & Load Shedding Forecasting (2019–2026)

A reproducible university machine-learning project using the supplied daily Bangladesh electricity dataset. It includes data cleaning, exploratory data analysis, feature engineering, model comparison, saved model artifacts, a Flask prediction interface, notebooks, and reports.

## Project Features

- Electricity demand forecasting using Machine Learning.
- Load shedding risk classification.
- Data cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- Feature engineering and model evaluation.
- Flask-based prediction dashboard.
- Model performance reports and visualizations.

## Dataset Information

- Raw records: 2,428
- Total columns: 45
- Date range: 2019-11-21 to 2026-08-03
- Missing values: 647
- Duplicate rows: 0
- Missing calendar dates: 20

## Project Structure

```text
Bangladesh_Electricity_Forecasting_Project/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── raw/
│   └── processed/
├── artifacts/
├── notebooks/
├── src/
├── templates/
├── static/
└── reports/
```

## Installation and Setup

1. Clone or download the repository.
2. Open the project folder in VS Code.
3. Create a virtual environment:

```bash
py -m venv venv
```

4. Activate the environment:

```bash
.\venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Run the Flask application:

```bash
python app.py
```

7. Open your browser and visit:

```text
http://127.0.0.1:5000
```

## Model Performance

The selected model is Ridge Regression.

2026 holdout test results:

- MAE: 769.56 MW
- RMSE: 1,045.31 MW
- MAPE: 5.81%
- R² Score: 0.8082

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Flask
- HTML
- CSS
- Jupyter Notebook
- Git and GitHub

## Important Note

This is an academic machine-learning project based on the supplied historical dataset. The Flask dashboard provides model-based estimates and is not connected to a live electricity grid data feed.