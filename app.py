import os, json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from datetime import date

ROOT=os.path.dirname(os.path.abspath(__file__))
MODEL=joblib.load(os.path.join(ROOT,"artifacts/load_forecast_model.joblib"))
RISK_MODEL=joblib.load(os.path.join(ROOT,"artifacts/load_shedding_risk_model.joblib"))
with open(os.path.join(ROOT,"artifacts/feature_columns.json")) as f: FEATURES=json.load(f)
with open(os.path.join(ROOT,"artifacts/risk_threshold.json")) as f: RISK_INFO=json.load(f)
app=Flask(__name__)

def make_input_features(form):
    target_date=pd.Timestamp(form.get("target_date") or date.today().isoformat())
    temp=float(form["temperature"])
    holiday=float(form.get("holiday_cat",0))
    morning=float(form["morning_forecast"])
    gas=float(form["gas"])
    coal=float(form["coal"])
    kaptai=float(form["kaptai"])
    maintenance=float(form["maintenance"])
    lag1=float(form["lag_1d"])
    lag7=float(form["lag_7d"])
    lag14=float(form.get("lag_14d") or lag7)
    day=target_date.day_of_year
    row={
      "year":target_date.year,"month":target_date.month,"day_of_week":target_date.day_of_week,
      "day_of_year":day,"is_weekend":int(target_date.day_of_week>=5),
      "day_sin":np.sin(2*np.pi*day/365.25),"day_cos":np.cos(2*np.pi*day/365.25),
      "month_sin":np.sin(2*np.pi*target_date.month/12),"month_cos":np.cos(2*np.pi*target_date.month/12),
      "Holiday_cat":holiday,"Maximum Temperature in Dhaka was":temp,
      "Minimum Generation Forecast up to 8:00 hrs.":morning,
      "Gas/LF limitation":gas,"Coal supply Limitation":coal,
      "Low water level in Kaptai lake":kaptai,"Plants under shut down/ maintenance":maintenance,
      "total_constraint_mw":gas+coal+kaptai+maintenance,
      "cooling_degree_above_30":max(temp-30,0)
    }
    for col in ["Max. Demand at eve. peak (Generation end)",
                "Evening-peak Generation (Generation end)"]:
        for lag,v in [(1,lag1),(7,lag7),(14,lag14)]:
            row[f"{col}_lag_{lag}d"]=v
    for lag in [1,7,14]:
        row[f"Minimum Generation Forecast up to 8:00 hrs._lag_{lag}d"]=morning
    for col,now in [("Max. Demand at eve. peak (Generation end)",lag1),
                    ("Maximum Temperature in Dhaka was",temp)]:
        for window in [7,14]:
            row[f"{col}_rolling_mean_{window}d"]=now
            row[f"{col}_rolling_std_{window}d"]=0.0
    return pd.DataFrame([[row.get(c,np.nan) for c in FEATURES]],columns=FEATURES)

@app.route("/",methods=["GET"])
def index():
    return render_template("index.html",today=date.today().isoformat())

@app.route("/predict",methods=["POST"])
def predict():
    try:
        X=make_input_features(request.form)
        demand=float(MODEL.predict(X)[0])
        risk=int(RISK_MODEL.predict(X)[0])
        risk_text="High load-shedding risk" if risk else "Lower load-shedding risk"
        return render_template("index.html",today=date.today().isoformat(),
            prediction=round(demand,2),risk=risk_text,
            threshold=RISK_INFO["training_75th_percentile_load_shedding_mw"])
    except (ValueError,KeyError) as exc:
        return render_template("index.html",today=date.today().isoformat(),error=f"Please check all inputs. Details: {exc}"),400

if __name__=="__main__":
    app.run(debug=True)
