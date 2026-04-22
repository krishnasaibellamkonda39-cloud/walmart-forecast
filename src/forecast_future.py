import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# ── Load full dataset ────────────────────────────────────────
df = pd.read_csv("data/walmart.csv")
df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
df = df[df['Store'] == 1].sort_values('Date').reset_index(drop=True)

# ── Feature engineering on ALL data ─────────────────────────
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

# ── Train on ALL 143 weeks — no test split ───────────────────
print("Training XGBoost on all historical data...")
model = xgb.XGBRegressor(
    n_estimators=300, learning_rate=0.05,
    max_depth=6, random_state=42, verbosity=0
)
model.fit(df[FEATURES], df['Weekly_Sales'])
print("Training done.")

# ── Build future dates (next 12 weeks) ──────────────────────
last_date    = df['Date'].max()
future_dates = pd.date_range(
    start=last_date + pd.Timedelta(weeks=1),
    periods=12, freq='W'
)

# ── Build future feature rows ────────────────────────────────
# For future weeks we use:
# - Known: Week, Month, Year (from the date)
# - Assumed: Holiday_Flag=0, use last known values for economic cols
# - Lag features: from the most recent actual sales

last_sales    = df['Weekly_Sales'].values
last_econ     = df[['Temperature','Fuel_Price','CPI','Unemployment']].iloc[-1]

future_rows   = []
rolling_window = list(last_sales[-4:])  # last 4 weeks for rolling avg

for i, date in enumerate(future_dates):
    lag1 = rolling_window[-1]
    lag2 = rolling_window[-2]
    lag4 = rolling_window[-4] if len(rolling_window) >= 4 else rolling_window[0]
    roll4 = np.mean(rolling_window[-4:])

    row = {
        'Week':         date.isocalendar()[1],
        'Month':        date.month,
        'Year':         date.year,
        'Holiday_Flag': 1 if date.month == 11 and date.day >= 20 else 0,
        'Temperature':  last_econ['Temperature'],
        'Fuel_Price':   last_econ['Fuel_Price'],
        'CPI':          last_econ['CPI'],
        'Unemployment': last_econ['Unemployment'],
        'Lag_1':        lag1,
        'Lag_2':        lag2,
        'Lag_4':        lag4,
        'Rolling_4':    roll4
    }
    future_rows.append(row)

    # Predict this week and use it as lag for next week
    pred = model.predict(pd.DataFrame([row]))[0]
    rolling_window.append(pred)

future_df = pd.DataFrame(future_rows)
future_df['Date']           = future_dates
future_df['Predicted_Sales'] = model.predict(future_df[FEATURES])

# ── Print forecast table ─────────────────────────────────────
print("\n" + "="*42)
print(f"{'Week':<12} {'Date':<14} {'Predicted Sales':>15}")
print("="*42)
for _, row in future_df.iterrows():
    flag = " <- holiday week" if row['Holiday_Flag'] == 1 else ""
    print(f"Week {int(row['Week']):<7} {str(row['Date'].date()):<14} "
          f"${row['Predicted_Sales']:>13,.0f}{flag}")
print("="*42)
print(f"Total predicted revenue (12 weeks): "
      f"${future_df['Predicted_Sales'].sum():,.0f}")

# ── Save forecast CSV ────────────────────────────────────────
future_df[['Date','Predicted_Sales','Holiday_Flag']].to_csv(
    "results/future_forecast.csv", index=False
)

# ── Plot ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 5))

# Show last 30 weeks of history for context
history = df.tail(30)
ax.plot(history['Date'], history['Weekly_Sales'],
        label='Historical sales', color='steelblue', linewidth=1.5)

# Connect history to forecast with a dotted line
ax.plot([history['Date'].iloc[-1], future_dates[0]],
        [history['Weekly_Sales'].iloc[-1], future_df['Predicted_Sales'].iloc[0]],
        color='gray', linewidth=1, linestyle=':')

# Plot forecast
ax.plot(future_df['Date'], future_df['Predicted_Sales'],
        label='Forecast (next 12 weeks)',
        color='#1D9E75', linewidth=2.5, linestyle='--', marker='o', markersize=5)

# Shade the forecast zone
ax.axvspan(future_dates[0], future_dates[-1],
           alpha=0.06, color='#1D9E75', label='Forecast window')

ax.set_title("XGBoost — 12-week future forecast, Walmart Store 1",
             fontsize=12, fontweight='bold')
ax.set_xlabel("Date")
ax.set_ylabel("Weekly Sales ($)")
ax.legend(fontsize=9)
ax.yaxis.set_major_formatter(
    plt.FuncFormatter(lambda v, _: f'${v:,.0f}')
)
plt.tight_layout()
plt.savefig("results/future_forecast.png", dpi=150)
plt.show()
print("Forecast chart saved to results/future_forecast.png")
print("Forecast CSV saved to results/future_forecast.csv")
