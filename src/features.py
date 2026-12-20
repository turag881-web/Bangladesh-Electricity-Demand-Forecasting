import numpy as np
import pandas as pd

TARGET = "Max. Demand at eve. peak (Generation end)"
TEMP = "Maximum Temperature in Dhaka was"
MORNING = "Minimum Generation Forecast up to 8:00 hrs."
CONSTRAINTS = ["Gas/LF limitation", "Coal supply Limitation",
               "Low water level in Kaptai lake", "Plants under shut down/ maintenance"]
ZONES = ["Dhaka", "Chattogram", "Rajshahi", "Mymensingh", "Sylhet",
         "Barishal", "Rangpur", "Cumilla", "Khulna"]
LOAD_COLS = [f"{z}_load" for z in ZONES]

def prepare_data(df):
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date")
    df = df.drop_duplicates(subset=["Date"], keep="first").set_index("Date")
    # Reindex to a daily calendar; time interpolation is performed only on numeric columns.
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="D")
    df = df.reindex(full_index)
    df.index.name = "Date"
    numeric = df.select_dtypes(include=[np.number]).columns
    # Never impute the primary outcome: rows without an observed target are excluded from model fitting.
    numeric_to_fill = [c for c in numeric if c != TARGET]
    df[numeric_to_fill] = df[numeric_to_fill].ffill().bfill()  # back-fill only leading startup gaps
    for col in ["Day of the week", "Holiday name"]:
        if col in df:
            df[col] = df[col].ffill().bfill()
    df["Year"] = df.index.year
    df["Month"] = df.index.month
    df["Day of the week"] = df.index.day_name()
    df["Holiday_cat"] = pd.to_numeric(df.get("Holiday_cat", 0), errors="coerce").fillna(0)
    df["total_national_load_shedding"] = df[LOAD_COLS].fillna(0).sum(axis=1)
    return df

def build_features(df):
    x = pd.DataFrame(index=df.index)
    x["year"] = df.index.year
    x["month"] = df.index.month
    x["day_of_week"] = df.index.dayofweek
    x["day_of_year"] = df.index.dayofyear
    x["is_weekend"] = (df.index.dayofweek >= 5).astype(int)
    x["day_sin"] = np.sin(2*np.pi*df.index.dayofyear/365.25)
    x["day_cos"] = np.cos(2*np.pi*df.index.dayofyear/365.25)
    x["month_sin"] = np.sin(2*np.pi*df.index.month/12)
    x["month_cos"] = np.cos(2*np.pi*df.index.month/12)
    for c in ["Holiday_cat", TEMP, MORNING] + CONSTRAINTS:
        x[c] = pd.to_numeric(df[c], errors="coerce")
    x["total_constraint_mw"] = x[CONSTRAINTS].sum(axis=1)
    x["cooling_degree_above_30"] = (x[TEMP]-30).clip(lower=0)
    for c in [TARGET, "Evening-peak Generation (Generation end)", MORNING]:
        for lag in [1,7,14]:
            x[f"{c}_lag_{lag}d"] = pd.to_numeric(df[c], errors="coerce").shift(lag)
    for c in [TARGET, TEMP]:
        shifted = pd.to_numeric(df[c], errors="coerce").shift(1)
        x[f"{c}_rolling_mean_7d"] = shifted.rolling(7, min_periods=3).mean()
        x[f"{c}_rolling_std_7d"] = shifted.rolling(7, min_periods=3).std()
        x[f"{c}_rolling_mean_14d"] = shifted.rolling(14, min_periods=5).mean()
        x[f"{c}_rolling_std_14d"] = shifted.rolling(14, min_periods=5).std()
    return x.replace([np.inf,-np.inf], np.nan)
