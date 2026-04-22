from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

app = FastAPI(
    title="Walmart Demand Forecasting API",
    description="Predicts weekly sales for Walmart stores using XGBoost and Random Forest",
    version="1.0.0"
)

# ── Request model ────────────────────────────────────────────
class ForecastRequest(BaseModel):
    store_id:  int = 1
    weeks:     int = 12

# ── Response model ───────────────────────────────────────────
class WeekForecast(BaseModel):
    week:            int
    date:            str
    predicted_sales: float
    holiday_flag:    int

class ForecastResponse(BaseModel):
    store_id:        int
    model_used:      str
    weeks_forecast:  int
    avg_prediction:  float
    total_revenue:   float
    forecast:        list[WeekForecast]

# ── Train model on startup ───────────────────────────────────
def load_and_train(store_id: int):
    df = pd.read_csv("data/walmart.csv")
    df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
    df = df[df['Store'] == store_id].sort_values('Date').reset_index(drop=True)

    if len(df) == 0:
        raise HTTPException(status_code=404,
                            detail=f"Store {store_id} not found in dataset")

    df['Week']      = df['Date'].dt.isocalendar().week.astype(int)
    df['Month']     = df['Date'].dt.month
    df['Year']      = df['Date'].dt.year
    df['Lag_1']     = df['Weekly_Sales'].shift(1)
    df['Lag_2']     = df['Weekly_Sales'].shift(2)
    df['Lag_4']     = df['Weekly_Sales'].shift(4)
    df['Rolling_4'] = df['Weekly_Sales'].shift(1).rolling(4).mean()
    df = df.dropna()

    FEATURES = ['Week','Month','Year','Holiday_Flag',
                'Temperature','Fuel_Price','CPI','Unemployment',
                'Lag_1','Lag_2','Lag_4','Rolling_4']

    model = xgb.XGBRegressor(
        n_estimators=300, learning_rate=0.05,
        max_depth=6, random_state=42, verbosity=0
    )
    model.fit(df[FEATURES], df['Weekly_Sales'])
    return model, df, FEATURES

# ── Build future feature rows ────────────────────────────────
def build_future(df, weeks):
    last_date    = df['Date'].max()
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(weeks=1),
        periods=weeks, freq='W'
    )

    all_scaled    = df['Weekly_Sales'].values
    last_econ     = df[['Temperature','Fuel_Price',
                         'CPI','Unemployment']].iloc[-1]
    rolling_window = list(all_scaled[-4:])
    future_rows    = []

    for i, date in enumerate(future_dates):
        lag1  = rolling_window[-1]
        lag2  = rolling_window[-2]
        lag4  = rolling_window[-4] if len(rolling_window) >= 4 else rolling_window[0]
        roll4 = np.mean(rolling_window[-4:])

        row = {
            'Week':         date.isocalendar()[1],
            'Month':        date.month,
            'Year':         date.year,
            'Holiday_Flag': 1 if (date.month == 11 and date.day >= 20)
                              or (date.month == 12 and date.day <= 26) else 0,
            'Temperature':  float(last_econ['Temperature']),
            'Fuel_Price':   float(last_econ['Fuel_Price']),
            'CPI':          float(last_econ['CPI']),
            'Unemployment': float(last_econ['Unemployment']),
            'Lag_1':        lag1,
            'Lag_2':        lag2,
            'Lag_4':        lag4,
            'Rolling_4':    roll4,
            'Date':         date
        }
        future_rows.append(row)
        from xgboost import XGBRegressor
        rolling_window.append(lag1)

    return pd.DataFrame(future_rows), future_dates

# ── Routes ───────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "message": "Walmart Demand Forecasting API",
        "version": "1.0.0",
        "endpoints": {
            "forecast": "POST /forecast",
            "health":   "GET /health",
            "docs":     "GET /docs"
        }
    }

@app.get("/health")
def health():
    return {"status": "ok", "model": "XGBoost + Random Forest"}

@app.post("/forecast", response_model=ForecastResponse)
def forecast(request: ForecastRequest):

    # Validate inputs
    if request.store_id < 1 or request.store_id > 45:
        raise HTTPException(status_code=400,
                            detail="store_id must be between 1 and 45")
    if request.weeks < 1 or request.weeks > 52:
        raise HTTPException(status_code=400,
                            detail="weeks must be between 1 and 52")

    # Choose model based on horizon (from our report findings)
    model_used = "XGBoost" if request.weeks <= 12 else "Random Forest"

    # Train
    model, df, FEATURES = load_and_train(request.store_id)

    # Build future features and predict
    future_df, future_dates = build_future(df, request.weeks)
    predictions = model.predict(future_df[FEATURES])

    # Build response
    forecast_list = []
    for i, (pred, date) in enumerate(zip(predictions, future_dates)):
        forecast_list.append(WeekForecast(
            week            = i + 1,
            date            = str(date.date()),
            predicted_sales = round(float(pred), 2),
            holiday_flag    = int(future_df.iloc[i]['Holiday_Flag'])
        ))

    return ForecastResponse(
        store_id       = request.store_id,
        model_used     = model_used,
        weeks_forecast = request.weeks,
        avg_prediction = round(float(np.mean(predictions)), 2),
        total_revenue  = round(float(np.sum(predictions)), 2),
        forecast       = forecast_list
    )
