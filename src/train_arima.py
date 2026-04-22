import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ── Load & prepare ──────────────────────────────────────────
df = pd.read_csv("data/walmart.csv")
df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
df = df[df['Store'] == 1].sort_values('Date').reset_index(drop=True)

# ── Split: last 12 weeks = test, rest = train ────────────────
train = df[:-12]
test  = df[-12:]

print(f"Training on {len(train)} weeks, testing on {len(test)} weeks")

# ── Train ARIMA ──────────────────────────────────────────────
print("Training ARIMA... (this may take 30 seconds)")
model     = ARIMA(train['Weekly_Sales'], order=(5, 1, 0))
model_fit = model.fit()

# ── Forecast ─────────────────────────────────────────────────
forecast = model_fit.forecast(steps=12)

# ── Evaluate ─────────────────────────────────────────────────
mae = mean_absolute_error(test['Weekly_Sales'], forecast)
print(f"\nARIMA MAE: ${mae:,.0f}")
print("(This means ARIMA's predictions are off by this amount on average)")

# ── Plot ─────────────────────────────────────────────────────
plt.figure(figsize=(12, 5))
plt.plot(train['Date'], train['Weekly_Sales'], label='Training data', color='steelblue')
plt.plot(test['Date'],  test['Weekly_Sales'],  label='Actual sales',  color='green',  linewidth=2)
plt.plot(test['Date'],  forecast,              label='ARIMA forecast',color='red',    linewidth=2, linestyle='--')
plt.title("ARIMA Forecast vs Actual — Walmart Store 1")
plt.xlabel("Date")
plt.ylabel("Weekly Sales ($)")
plt.legend()
plt.tight_layout()
plt.savefig("results/arima_forecast.png")
plt.show()
print("Chart saved to results/arima_forecast.png")