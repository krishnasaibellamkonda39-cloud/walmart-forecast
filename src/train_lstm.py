
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ── Load & prepare ───────────────────────────────────────────
df = pd.read_csv("data/walmart.csv")
df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
df = df[df['Store'] == 1].sort_values('Date').reset_index(drop=True)

# ── Split ────────────────────────────────────────────────────
train = df[:-12]
test  = df[-12:]

# ── Scale data to 0–1 ───────────────────────────────────────
scaler = MinMaxScaler()
all_scaled = scaler.fit_transform(df[['Weekly_Sales']])

# ── Create sequences (look back 10 weeks to predict next) ───
WINDOW = 10

def make_sequences(data, window):
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i-window:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

X_train, y_train = make_sequences(all_scaled[:len(train)], WINDOW)

# ── Train neural network model ───────────────────────────────
print("Training neural network model... (about 30 seconds)")
model = MLPRegressor(
    hidden_layer_sizes=(50, 25),
    activation='relu',
    max_iter=500,
    random_state=42,
    verbose=False
)
model.fit(X_train, y_train)
print("Training done.")

# ── Forecast next 12 weeks ───────────────────────────────────
preds_scaled = []
for i in range(12):
    idx = len(train) - WINDOW + i
    seq = all_scaled[idx:idx+WINDOW, 0].reshape(1, -1)
    pred = model.predict(seq)
    preds_scaled.append(pred[0])

# ── Inverse scale back to dollars ───────────────────────────
preds = scaler.inverse_transform(
    np.array(preds_scaled).reshape(-1, 1)
).flatten()

# ── Evaluate ─────────────────────────────────────────────────
mae = mean_absolute_error(test['Weekly_Sales'], preds)
print(f"\nNeural Network MAE: ${mae:,.0f}")
print("(Compare this to ARIMA: $59,013 and Prophet: $162,877)")

# ── Plot ─────────────────────────────────────────────────────
plt.figure(figsize=(12, 5))
plt.plot(train['Date'], train['Weekly_Sales'], label='Training data',        color='steelblue')
plt.plot(test['Date'],  test['Weekly_Sales'],  label='Actual sales',         color='green',  linewidth=2)
plt.plot(test['Date'],  preds,                 label='Neural Network forecast', color='purple', linewidth=2, linestyle='--')
plt.title("Neural Network Forecast vs Actual — Walmart Store 1")
plt.xlabel("Date")
plt.ylabel("Weekly Sales ($)")
plt.legend()
plt.tight_layout()
plt.savefig("results/nn_forecast.png")
plt.show()
print("Chart saved to results/nn_forecast.png")
