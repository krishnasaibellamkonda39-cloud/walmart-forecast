import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# ── Load & prepare ───────────────────────────────────────────
df = pd.read_csv("data/walmart.csv")
df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
df = df[df['Store'] == 1].sort_values('Date').reset_index(drop=True)

# ── Feature engineering ──────────────────────────────────────
# This is the KEY difference from ARIMA/Prophet.
# We give these models EXTRA clues from the dataset columns.
df['Week']         = df['Date'].dt.isocalendar().week.astype(int)
df['Month']        = df['Date'].dt.month
df['Year']         = df['Date'].dt.year
df['Lag_1']        = df['Weekly_Sales'].shift(1)   # sales 1 week ago
df['Lag_2']        = df['Weekly_Sales'].shift(2)   # sales 2 weeks ago
df['Lag_4']        = df['Weekly_Sales'].shift(4)   # sales 4 weeks ago
df['Rolling_4']    = df['Weekly_Sales'].shift(1).rolling(4).mean()  # avg last 4 weeks

df = df.dropna()  # remove rows with missing lag values

# ── Define features and target ───────────────────────────────
FEATURES = [
    'Week', 'Month', 'Year',
    'Holiday_Flag', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment',
    'Lag_1', 'Lag_2', 'Lag_4', 'Rolling_4'
]
TARGET = 'Weekly_Sales'

# ── Split: last 12 weeks = test ──────────────────────────────
train = df[:-12]
test  = df[-12:]

X_train = train[FEATURES]
y_train = train[TARGET]
X_test  = test[FEATURES]
y_test  = test[TARGET]

print(f"Training on {len(train)} weeks, testing on {len(test)} weeks")
print(f"Features used: {len(FEATURES)}")

# ────────────────────────────────────────────────────────────
# MODEL 1 — RANDOM FOREST
# ────────────────────────────────────────────────────────────
print("\nTraining Random Forest...")
rf_model = RandomForestRegressor(
    n_estimators=200,    # 200 trees in the forest
    max_depth=10,        # how deep each tree can grow
    random_state=42
)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_mae  = mean_absolute_error(y_test, rf_pred)
print(f"Random Forest MAE: ${rf_mae:,.0f}")

# ────────────────────────────────────────────────────────────
# MODEL 2 — XGBOOST
# ────────────────────────────────────────────────────────────
print("\nTraining XGBoost...")
xgb_model = xgb.XGBRegressor(
    n_estimators=300,    # 300 boosting rounds
    learning_rate=0.05,  # how much to correct each round
    max_depth=6,         # tree depth per round
    random_state=42,
    verbosity=0
)
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)
xgb_mae  = mean_absolute_error(y_test, xgb_pred)
print(f"XGBoost MAE:        ${xgb_mae:,.0f}")

# ────────────────────────────────────────────────────────────
# FEATURE IMPORTANCE — what clues matter most to XGBoost?
# ────────────────────────────────────────────────────────────
importance = pd.Series(
    xgb_model.feature_importances_, index=FEATURES
).sort_values(ascending=True)

# ── Final results table ──────────────────────────────────────
print("\n" + "="*42)
print(f"{'Model':<22} {'MAE':>10} {'vs ARIMA':>8}")
print("="*42)
results = {
    'ARIMA':          59013,
    'Neural Network': 67721,
    'Prophet':        162877,
    'Random Forest':  int(rf_mae),
    'XGBoost':        int(xgb_mae),
}
arima_mae = 59013
for name, mae in sorted(results.items(), key=lambda x: x[1]):
    diff = mae - arima_mae
    diff_str = f"+${diff:,.0f}" if diff > 0 else f"-${abs(diff):,.0f}"
    winner = "  <-- BEST" if mae == min(results.values()) else ""
    print(f"{name:<22} ${mae:>9,} {diff_str:>8}{winner}")
print("="*42)

# ── Plot 1: Forecast comparison ──────────────────────────────
fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(train['Date'], train['Weekly_Sales'],
        label='Training data',     color='steelblue', linewidth=1)
ax.plot(test['Date'],  y_test,
        label='Actual sales',      color='green',  linewidth=2.5)
ax.plot(test['Date'],  rf_pred,
        label=f'Random Forest  MAE: ${rf_mae:,.0f}',
        color='coral',  linewidth=2, linestyle='--')
ax.plot(test['Date'],  xgb_pred,
        label=f'XGBoost        MAE: ${xgb_mae:,.0f}',
        color='purple', linewidth=2, linestyle='--')
ax.set_title("XGBoost & Random Forest vs Actual — Walmart Store 1",
             fontsize=12, fontweight='bold')
ax.set_xlabel("Date")
ax.set_ylabel("Weekly Sales ($)")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig("results/tree_models_forecast.png", dpi=150)
plt.show()

# ── Plot 2: Feature importance ───────────────────────────────
fig2, ax2 = plt.subplots(figsize=(8, 5))
colors = ['#7F77DD' if v == importance.max()
          else '#B4B2A9' for v in importance.values]
importance.plot(kind='barh', ax=ax2, color=colors)
ax2.set_title("XGBoost — which features matter most?", fontweight='bold')
ax2.set_xlabel("Importance score")
plt.tight_layout()
plt.savefig("results/feature_importance.png", dpi=150)
plt.show()
print("\nBoth charts saved to results/")
