import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ── Load & prepare ───────────────────────────────────────────
df = pd.read_csv("data/walmart.csv")
df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
df = df[df['Store'] == 1].sort_values('Date').reset_index(drop=True)

train = df[:-12]
test  = df[-12:]

print("Training all 3 models... please wait")

# ── ARIMA ────────────────────────────────────────────────────
arima_model  = ARIMA(train['Weekly_Sales'], order=(5,1,0)).fit()
arima_pred   = arima_model.forecast(steps=12).values
arima_mae    = mean_absolute_error(test['Weekly_Sales'], arima_pred)

# ── Prophet ──────────────────────────────────────────────────
train_p      = train.rename(columns={'Date':'ds','Weekly_Sales':'y'})
prophet_model= Prophet(weekly_seasonality=True, yearly_seasonality=True)
prophet_model.fit(train_p)
future       = prophet_model.make_future_dataframe(periods=12, freq='W')
forecast     = prophet_model.predict(future)
prophet_pred = forecast['yhat'].tail(12).values
prophet_mae  = mean_absolute_error(test['Weekly_Sales'], prophet_pred)

# ── Neural Network ───────────────────────────────────────────
scaler       = MinMaxScaler()
all_scaled   = scaler.fit_transform(df[['Weekly_Sales']])
WINDOW       = 10

def make_sequences(data, window):
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i-window:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

X_train, y_train = make_sequences(all_scaled[:len(train)], WINDOW)
nn_model = MLPRegressor(hidden_layer_sizes=(50,25), activation='relu',
                        max_iter=500, random_state=42)
nn_model.fit(X_train, y_train)

preds_scaled = []
for i in range(12):
    idx = len(train) - WINDOW + i
    seq = all_scaled[idx:idx+WINDOW, 0].reshape(1, -1)
    preds_scaled.append(nn_model.predict(seq)[0])

nn_pred = scaler.inverse_transform(
    np.array(preds_scaled).reshape(-1,1)).flatten()
nn_mae  = mean_absolute_error(test['Weekly_Sales'], nn_pred)

# ── Print results table ──────────────────────────────────────
print("\n" + "="*45)
print(f"{'Model':<20} {'MAE':>10} {'Winner?':>10}")
print("="*45)
print(f"{'ARIMA':<20} ${arima_mae:>9,.0f} {'✓ BEST' if arima_mae == min(arima_mae, prophet_mae, nn_mae) else ''}")
print(f"{'Prophet':<20} ${prophet_mae:>9,.0f} {'✓ BEST' if prophet_mae == min(arima_mae, prophet_mae, nn_mae) else ''}")
print(f"{'Neural Network':<20} ${nn_mae:>9,.0f} {'✓ BEST' if nn_mae == min(arima_mae, prophet_mae, nn_mae) else ''}")
print("="*45)
print("(Lower MAE = better. MAE = average $ error per week)")

# ── Final comparison chart ───────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 6))

ax.plot(train['Date'], train['Weekly_Sales'],
        label='Training data', color='steelblue', linewidth=1.2)
ax.plot(test['Date'],  test['Weekly_Sales'],
        label='Actual sales',  color='green', linewidth=2.5)
ax.plot(test['Date'],  arima_pred,
        label=f'ARIMA          MAE: ${arima_mae:,.0f}',
        color='red',    linewidth=2, linestyle='--')
ax.plot(test['Date'],  prophet_pred,
        label=f'Prophet        MAE: ${prophet_mae:,.0f}',
        color='orange', linewidth=2, linestyle='--')
ax.plot(test['Date'],  nn_pred,
        label=f'Neural Network MAE: ${nn_mae:,.0f}',
        color='purple', linewidth=2, linestyle='--')

ax.set_title("All 3 Models vs Actual — Walmart Store 1 (Final Comparison)",
             fontsize=13, fontweight='bold')
ax.set_xlabel("Date")
ax.set_ylabel("Weekly Sales ($)")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig("results/final_comparison.png", dpi=150)
plt.show()
print("\nFinal chart saved to results/final_comparison.png")
