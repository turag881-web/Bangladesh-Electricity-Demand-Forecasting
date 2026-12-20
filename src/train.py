import os, json, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from features import prepare_data, build_features, TARGET

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(ROOT,"artifacts"),exist_ok=True)
os.makedirs(os.path.join(ROOT,"reports"),exist_ok=True)
os.makedirs(os.path.join(ROOT,"data/processed"),exist_ok=True)

raw=pd.read_csv(os.path.join(ROOT,"data/raw/electricity_daily.csv"))
df=prepare_data(raw)
X=build_features(df)
y=pd.to_numeric(df[TARGET],errors="coerce")
data=X.copy()
data["target"]=y
data=data.dropna(subset=["target"])
# Keep the specified chronological protocol; dates before the first complete lag are excluded naturally.
train_mask=data.index.year<=2024
val_mask=data.index.year==2025
test_mask=data.index.year==2026
train=data.loc[train_mask].dropna(subset=X.columns.tolist())
val=data.loc[val_mask].dropna(subset=X.columns.tolist())
test=data.loc[test_mask].dropna(subset=X.columns.tolist())
if len(train)<100 or len(test)<10:
    raise ValueError("Not enough usable chronological data for the required train/test split.")
feature_cols=X.columns.tolist()
models={
 "Ridge": Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler()),("model",Ridge())]),
 "Random Forest": Pipeline([("imputer",SimpleImputer(strategy="median")),("model",RandomForestRegressor(n_estimators=350,max_depth=12,min_samples_leaf=2,random_state=42,n_jobs=-1))]),
 "Gradient Boosting": Pipeline([("imputer",SimpleImputer(strategy="median")),("model",GradientBoostingRegressor(n_estimators=250,learning_rate=0.04,max_depth=2,loss="huber",random_state=42))])
}
# TimeSeriesSplit tuning for the Ridge baseline; never shuffle chronological observations.
ridge_search=GridSearchCV(models["Ridge"],{"model__alpha":[0.1,1.0,10.0,100.0]},
                          cv=TimeSeriesSplit(n_splits=4),scoring="neg_mean_absolute_error",n_jobs=-1)
ridge_search.fit(train[feature_cols],train["target"])
models["Ridge"]=ridge_search.best_estimator_
validation_scores=[]
for name,model in models.items():
    model.fit(train[feature_cols],train["target"])
    val_pred=model.predict(val[feature_cols])
    validation_scores.append((name,mean_absolute_error(val["target"],val_pred)))
best_name=min(validation_scores,key=lambda x:x[1])[0]
# Refit the validation-selected model on training + validation years before final 2026 holdout.
final_train=pd.concat([train,val]).sort_index()
best=models[best_name]
best.fit(final_train[feature_cols],final_train["target"])
pred=best.predict(test[feature_cols])
metrics=pd.DataFrame([{"Model":name,"Validation_MAE_MW":score} for name,score in validation_scores])
metrics["Selected_for_final_test"]=metrics["Model"].eq(best_name)
test_metrics={"MAE_MW":mean_absolute_error(test["target"],pred),
              "RMSE_MW":mean_squared_error(test["target"],pred)**0.5,
              "MAPE_percent":mean_absolute_percentage_error(test["target"],pred)*100,
              "R2":r2_score(test["target"],pred)}
metrics.to_csv(os.path.join(ROOT,"reports/model_comparison.csv"),index=False)
joblib.dump(best,os.path.join(ROOT,"artifacts/load_forecast_model.joblib"))
with open(os.path.join(ROOT,"artifacts/feature_columns.json"),"w") as f: json.dump(feature_cols,f,indent=2)
# Secondary load-shedding risk classifier: risk threshold is training-period 75th percentile.
load_target=df["total_national_load_shedding"].reindex(data.index)
threshold=float(load_target.loc[final_train.index].quantile(.75))
risk_y=(load_target>threshold).astype(int)
risk_data=X.copy()
risk_data["risk"]=risk_y
risk_train=risk_data.loc[final_train.index].dropna(subset=feature_cols)
risk_model=Pipeline([("imputer",SimpleImputer(strategy="median")),
                     ("model",RandomForestClassifier(n_estimators=250,max_depth=10,class_weight="balanced",random_state=42,n_jobs=-1))])
risk_model.fit(risk_train[feature_cols],risk_train["risk"])
risk_test=risk_data.loc[test.index].dropna(subset=feature_cols)
risk_pred=risk_model.predict(risk_test[feature_cols])
risk_metrics={"accuracy":accuracy_score(risk_test["risk"],risk_pred),
              "precision":precision_score(risk_test["risk"],risk_pred,zero_division=0),
              "recall":recall_score(risk_test["risk"],risk_pred,zero_division=0),
              "f1":f1_score(risk_test["risk"],risk_pred,zero_division=0)}
with open(os.path.join(ROOT,"reports/load_shedding_risk_metrics.json"),"w") as f: json.dump({k:float(v) for k,v in risk_metrics.items()},f,indent=2)
joblib.dump(risk_model,os.path.join(ROOT,"artifacts/load_shedding_risk_model.joblib"))
with open(os.path.join(ROOT,"artifacts/risk_threshold.json"),"w") as f:
    json.dump({"training_75th_percentile_load_shedding_mw":threshold},f,indent=2)
# Holdout predictions
pd.DataFrame({"Date":test.index,"Actual_Demand_MW":test["target"],"Predicted_Demand_MW":pred}).to_csv(
    os.path.join(ROOT,"reports/test_predictions.csv"),index=False)
# Peak summer diagnostics: April-August 2026 holdout dates with Dhaka maximum temperature >34 C.
test_temp=df.loc[test.index,"Maximum Temperature in Dhaka was"]
summer_mask=test_temp.gt(34) & test.index.month.isin([4,5,6,7,8])
if summer_mask.any():
    summer_actual=test.loc[summer_mask,"target"]
    summer_pred=pd.Series(pred,index=test.index).loc[summer_mask]
    summer_metrics={"days":int(summer_mask.sum()),
                    "MAE_MW":mean_absolute_error(summer_actual,summer_pred),
                    "RMSE_MW":mean_squared_error(summer_actual,summer_pred)**0.5,
                    "MAPE_percent":mean_absolute_percentage_error(summer_actual,summer_pred)*100}
else:
    summer_metrics={"days":0,"note":"No 2026 holdout days met April-August and temperature >34 C criteria."}
with open(os.path.join(ROOT,"reports/peak_summer_metrics.json"),"w") as f: json.dump(summer_metrics,f,indent=2)
# Visualizations
plt.figure(figsize=(11,5))
plt.plot(test.index,test["target"],label="Actual",linewidth=1.5)
plt.plot(test.index,pred,label="Predicted",linewidth=1.5)
plt.title("2026 Holdout: Actual vs Predicted National Peak Demand")
plt.xlabel("Date"); plt.ylabel("Demand (MW)"); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(ROOT,"reports/actual_vs_predicted.png"),dpi=160); plt.close()
plt.figure(figsize=(10,5))
df[TARGET].resample("YE").mean().plot(kind="bar")
plt.title("Average National Peak Demand by Year"); plt.ylabel("MW"); plt.tight_layout()
plt.savefig(os.path.join(ROOT,"reports/yearly_demand.png"),dpi=160); plt.close()
# Feature importance for tree models
est=best.named_steps["model"]
if hasattr(est,"feature_importances_"):
    imp=pd.Series(est.feature_importances_,index=feature_cols)
elif hasattr(est,"coef_"):
    imp=pd.Series(np.abs(est.coef_),index=feature_cols)
else:
    imp=pd.Series(dtype=float)
if not imp.empty:
    imp=imp.sort_values(ascending=False).head(15)
    imp.to_csv(os.path.join(ROOT,"reports/feature_importance.csv"),header=["importance"])
    plt.figure(figsize=(9,6)); imp.sort_values().plot(kind="barh")
    plt.title(f"Top Feature Importance / Absolute Coefficient — {best_name}"); plt.tight_layout()
    plt.savefig(os.path.join(ROOT,"reports/feature_importance.png"),dpi=160); plt.close()
# data audit
audit={"raw_rows":int(len(raw)),"raw_columns":int(raw.shape[1]),"date_start":str(pd.to_datetime(raw["Date"]).min().date()),
       "date_end":str(pd.to_datetime(raw["Date"]).max().date()),"raw_duplicate_rows":int(raw.duplicated().sum()),
       "raw_missing_values_total":int(raw.isna().sum().sum()),"daily_reindexed_rows":int(len(df)),
       "missing_calendar_dates_added":int(len(df)-raw["Date"].nunique()),
       "train_rows":int(len(train)),"validation_rows":int(len(val)),"final_fit_rows":int(len(final_train)),"test_rows":int(len(test)),
       "best_model":best_name,"ridge_best_alpha":float(models["Ridge"].named_steps["model"].alpha),
       "validation_mae_by_model":{name:float(score) for name,score in validation_scores},
       "test_metrics":{k:float(v) for k,v in test_metrics.items()},
       "risk_metrics":{k:float(v) for k,v in risk_metrics.items()},"peak_summer_metrics":summer_metrics,
       "risk_threshold_mw":threshold}
with open(os.path.join(ROOT,"reports/data_audit.json"),"w") as f: json.dump(audit,f,indent=2)
df.to_csv(os.path.join(ROOT,"data/processed/cleaned_daily_dataset.csv"))
print(json.dumps(audit,indent=2))
print(metrics.to_string(index=False))
print("2026 test metrics:",test_metrics)
print("Load-shedding risk metrics:",risk_metrics)
print("Peak summer metrics:",summer_metrics)
