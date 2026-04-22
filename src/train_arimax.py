import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ── Load & prepare ───────────────────────────────────────────
df = pd.read_csv("data/walmart.csv")
df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
df = df[df['Store'] == 1].sort_values('Date').reset_index(drop=True)

# ── Extra columns we'll give ARIMAX ─────────────────────────
EXOG_COLS = ['Holiday_Flag', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment']

# ── Split ────────────────────────────────────────────────────
train = df[:-12]
test  = df[-12:]

X_train = train[EXOG_COLS]
X_test  = test[EXOG_COLS]

# ── Train plain ARIMA (no extra info) — for comparison ───────
print("Training plain ARIMA...")
arima = ARIMA(train['Weekly_Sales'], order=(5,1,0)).fit()
arima_pred = arima.forecast(steps=12)
arima_mae  = mean_absolute_error(test['Weekly_Sales'], arima_pred)
print(f"ARIMA MAE:  ${arima_mae:,.0f}")

# ── Train ARIMAX (with extra info) ───────────────────────────
print("Training ARIMAX (ARIMA + extra columns)...")
arimax = ARIMA(
    train['Weekly_Sales'],
    exog=X_train,          # <-- this is the only difference
    order=(5,1,0)
).fit()

arimax_pred = arimax.forecast(steps=12, exog=X_test)
arimax_mae  = mean_absolute_error(test['Weekly_Sales'], arimax_pred)
print(f"ARIMAX MAE: ${arimax_mae:,.0f}")

# ── Did extra info help? ─────────────────────────────────────
diff = arima_mae - arimax_mae
if diff > 0:
    print(f"\nARIMAX improved by ${diff:,.0f} — extra info helped")
else:
    print(f"\nARIMAX got worse by ${abs(diff):,.0f} — extra info didn't help here")

# ── Full scoreboard ──────────────────────────────────────────
print("\n" + "="*40)
print(f"{'Model':<20} {'MAE':>12}")
print("="*40)
scores = {
    'XGBoost':       41376,
    'Random Forest': 47085,
    'ARIMA':         int(arima_mae),
    'ARIMAX':        int(arimax_mae),
    'Neural Network':67721,
    'Prophet':       162877,
}
for name, mae in sorted(scores.items(), key=lambda x: x[1]):
    best = "  <- best" if mae == min(scores.values()) else ""
    print(f"{name:<20} ${mae:>10,}{best}")
print("="*40)

# ── Plot ─────────────────────────────────────────────────────
plt.figure(figsize=(13, 5))
plt.plot(train['Date'], train['Weekly_Sales'],
         label='Training data', color='steelblue', linewidth=1)
plt.plot(test['Date'],  test['Weekly_Sales'],
         label='Actual sales',  color='green', linewidth=2.5)
plt.plot(test['Date'],  arima_pred,
         label=f'ARIMA   MAE: ${arima_mae:,.0f}',
         color='red',    linewidth=2, linestyle='--')
plt.plot(test['Date'],  arimax_pred,
         label=f'ARIMAX  MAE: ${arimax_mae:,.0f}',
         color='orange', linewidth=2, linestyle='--')
plt.title("ARIMA vs ARIMAX — does extra information help?",
          fontsize=12, fontweight='bold')
plt.xlabel("Date")
plt.ylabel("Weekly Sales ($)")
plt.legend(fontsize=9)
plt.tight_layout()
plt.savefig("results/arimax_comparison.png", dpi=150)
plt.show()
print("Chart saved to results/arimax_comparison.png")
