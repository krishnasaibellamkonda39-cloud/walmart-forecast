import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ── Load & prepare ───────────────────────────────────────────
df = pd.read_csv("data/walmart.csv")
df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
df = df[df['Store'] == 1].sort_values('Date').reset_index(drop=True)

# ── Split: last 12 weeks = test ──────────────────────────────
train = df[:-12]
test  = df[-12:]

# ── Prophet needs columns named 'ds' and 'y' ────────────────
train_p = train.rename(columns={'Date': 'ds', 'Weekly_Sales': 'y'})

# ── Train Prophet ────────────────────────────────────────────
print("Training Prophet...")
model = Prophet(weekly_seasonality=True, yearly_seasonality=True)
model.fit(train_p)

# ── Forecast ─────────────────────────────────────────────────
future   = model.make_future_dataframe(periods=12, freq='W')
forecast = model.predict(future)

# Get only the 12 test weeks
pred = forecast[['ds', 'yhat']].tail(12)

# ── Evaluate ─────────────────────────────────────────────────
mae = mean_absolute_error(test['Weekly_Sales'], pred['yhat'])
print(f"\nProphet MAE: ${mae:,.0f}")
print("(Compare this to ARIMA's MAE — lower is better)")

# ── Plot ─────────────────────────────────────────────────────
plt.figure(figsize=(12, 5))
plt.plot(train['Date'], train['Weekly_Sales'], label='Training data',    color='steelblue')
plt.plot(test['Date'],  test['Weekly_Sales'],  label='Actual sales',     color='green',  linewidth=2)
plt.plot(pred['ds'],    pred['yhat'],          label='Prophet forecast', color='orange', linewidth=2, linestyle='--')
plt.title("Prophet Forecast vs Actual — Walmart Store 1")
plt.xlabel("Date")
plt.ylabel("Weekly Sales ($)")
plt.legend()
plt.tight_layout()
plt.savefig("results/prophet_forecast.png")
plt.show()
print("Chart saved to results/prophet_forecast.png")