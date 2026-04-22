import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# ── Load & prepare ───────────────────────────────────────────
df = pd.read_csv("data/walmart.csv")
df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
df = df[df['Store'] == 1].sort_values('Date').reset_index(drop=True)

# ── Half split ───────────────────────────────────────────────
half       = len(df) // 2
train      = df[:half].reset_index(drop=True)
test       = df[half:].reset_index(drop=True)
test_steps = len(test)

print(f"Total weeks : {len(df)}")
print(f"Train weeks : {len(train)}  ({train['Date'].min().date()} → {train['Date'].max().date()})")
print(f"Test weeks  : {len(test)}   ({test['Date'].min().date()} → {test['Date'].max().date()})")
print(f"\nTraining all models on first half, forecasting second half...\n")

predictions = {}

# ────────────────────────────────────────────────────────────
# MODEL 1 — ARIMA
# ────────────────────────────────────────────────────────────
print("Training ARIMA...")
arima_model = ARIMA(train['Weekly_Sales'], order=(5,1,0)).fit()
predictions['ARIMA'] = arima_model.forecast(steps=test_steps).values
print(f"  ARIMA done. MAE: ${mean_absolute_error(test['Weekly_Sales'], predictions['ARIMA']):,.0f}")

# ────────────────────────────────────────────────────────────
# MODEL 2 — PROPHET
# ────────────────────────────────────────────────────────────
print("Training Prophet...")
train_p = train.rename(columns={'Date':'ds','Weekly_Sales':'y'})
prophet_model = Prophet(weekly_seasonality=True, yearly_seasonality=True)
prophet_model.fit(train_p)
future = prophet_model.make_future_dataframe(periods=test_steps, freq='W')
forecast = prophet_model.predict(future)
predictions['Prophet'] = forecast['yhat'].tail(test_steps).values
print(f"  Prophet done. MAE: ${mean_absolute_error(test['Weekly_Sales'], predictions['Prophet']):,.0f}")

# ────────────────────────────────────────────────────────────
# MODEL 3 — NEURAL NETWORK
# ────────────────────────────────────────────────────────────
print("Training Neural Network...")
WINDOW = 10
scaler     = MinMaxScaler()
all_scaled = scaler.fit_transform(df[['Weekly_Sales']])
train_scaled = all_scaled[:half]

def make_sequences(data, window):
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i-window:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

X_tr, y_tr = make_sequences(train_scaled, WINDOW)
nn_model = MLPRegressor(hidden_layer_sizes=(50,25), activation='relu',
                        max_iter=500, random_state=42)
nn_model.fit(X_tr, y_tr)

nn_preds_scaled = []
for i in range(test_steps):
    idx = half - WINDOW + i
    seq = all_scaled[idx:idx+WINDOW, 0].reshape(1, -1)
    nn_preds_scaled.append(nn_model.predict(seq)[0])

predictions['Neural Network'] = scaler.inverse_transform(
    np.array(nn_preds_scaled).reshape(-1,1)).flatten()
print(f"  Neural Network done. MAE: ${mean_absolute_error(test['Weekly_Sales'], predictions['Neural Network']):,.0f}")

# ────────────────────────────────────────────────────────────
# FEATURE ENGINEERING for tree models
# ────────────────────────────────────────────────────────────
df['Week']      = df['Date'].dt.isocalendar().week.astype(int)
df['Month']     = df['Date'].dt.month
df['Year']      = df['Date'].dt.year
df['Lag_1']     = df['Weekly_Sales'].shift(1)
df['Lag_2']     = df['Weekly_Sales'].shift(2)
df['Lag_4']     = df['Weekly_Sales'].shift(4)
df['Rolling_4'] = df['Weekly_Sales'].shift(1).rolling(4).mean()
df_feat = df.dropna().reset_index(drop=True)

# Re-split after feature engineering
half_feat  = len(df_feat) // 2
train_feat = df_feat[:half_feat]
test_feat  = df_feat[half_feat:]

FEATURES = ['Week','Month','Year','Holiday_Flag',
            'Temperature','Fuel_Price','CPI','Unemployment',
            'Lag_1','Lag_2','Lag_4','Rolling_4']

# ────────────────────────────────────────────────────────────
# MODEL 4 — RANDOM FOREST
# ────────────────────────────────────────────────────────────
print("Training Random Forest...")
rf_model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
rf_model.fit(train_feat[FEATURES], train_feat['Weekly_Sales'])
predictions['Random Forest'] = rf_model.predict(test_feat[FEATURES])
print(f"  Random Forest done. MAE: ${mean_absolute_error(test_feat['Weekly_Sales'], predictions['Random Forest']):,.0f}")

# ────────────────────────────────────────────────────────────
# MODEL 5 — XGBOOST
# ────────────────────────────────────────────────────────────
print("Training XGBoost...")
xgb_model = xgb.XGBRegressor(n_estimators=300, learning_rate=0.05,
                               max_depth=6, random_state=42, verbosity=0)
xgb_model.fit(train_feat[FEATURES], train_feat['Weekly_Sales'])
predictions['XGBoost'] = xgb_model.predict(test_feat[FEATURES])
print(f"  XGBoost done. MAE: ${mean_absolute_error(test_feat['Weekly_Sales'], predictions['XGBoost']):,.0f}")

# ────────────────────────────────────────────────────────────
# RESULTS TABLE
# ────────────────────────────────────────────────────────────
print("\n" + "="*62)
print(f"{'Rank':<6}{'Model':<18}{'MAE':>12}{'RMSE':>14}{'Verdict':>14}")
print("="*62)

scores = {}
for name, pred in predictions.items():
    actual = test_feat['Weekly_Sales'] if name in ['Random Forest','XGBoost'] else test['Weekly_Sales']
    mae  = mean_absolute_error(actual, pred)
    rmse = np.sqrt(mean_squared_error(actual, pred))
    scores[name] = {'mae': mae, 'rmse': rmse, 'pred': pred}

ranked = sorted(scores.items(), key=lambda x: x[1]['mae'])
for i, (name, s) in enumerate(ranked):
    verdict = "BEST" if i == 0 else ("WORST" if i == len(ranked)-1 else "")
    print(f"{i+1:<6}{name:<18}${s['mae']:>10,.0f}  ${s['rmse']:>10,.0f}  {verdict}")
print("="*62)

# ────────────────────────────────────────────────────────────
# PLOT 1 — All models vs actual (full second half)
# ────────────────────────────────────────────────────────────
colors = {
    'ARIMA':          '#888780',
    'Prophet':        '#EF9F27',
    'Neural Network': '#7F77DD',
    'Random Forest':  '#D85A30',
    'XGBoost':        '#1D9E75',
}

fig, axes = plt.subplots(3, 1, figsize=(14, 16))

# ── Top: all models together ─────────────────────────────────
ax = axes[0]
ax.plot(train['Date'].values[-20:],
        train['Weekly_Sales'].values[-20:],
        color='steelblue', linewidth=1.5, label='Training data (last 20 weeks)')
ax.plot(test['Date'], test['Weekly_Sales'],
        color='black', linewidth=2.5, label='Actual sales (second half)', zorder=5)
for name, s in scores.items():
    dates = test_feat['Date'] if name in ['Random Forest','XGBoost'] else test['Date']
    ax.plot(dates, s['pred'], color=colors[name],
            linewidth=1.5, linestyle='--', label=f"{name} (MAE: ${s['mae']:,.0f})", alpha=0.85)
ax.set_title("All models vs actual — second half of dataset", fontsize=12, fontweight='bold')
ax.set_ylabel("Weekly Sales ($)")
ax.legend(fontsize=8, loc='upper left')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_: f'${v:,.0f}'))

# ── Middle: best model zoomed in ─────────────────────────────
best_name = ranked[0][0]
best_pred = ranked[0][1]['pred']
best_dates = test_feat['Date'] if best_name in ['Random Forest','XGBoost'] else test['Date']
best_actual = test_feat['Weekly_Sales'] if best_name in ['Random Forest','XGBoost'] else test['Weekly_Sales']

ax2 = axes[1]
ax2.plot(best_dates, best_actual,
         color='black', linewidth=2.5, label='Actual sales')
ax2.plot(best_dates, best_pred,
         color=colors[best_name], linewidth=2, linestyle='--',
         label=f'{best_name} forecast (MAE: ${ranked[0][1]["mae"]:,.0f})')
ax2.fill_between(best_dates,
                 best_actual.values if hasattr(best_actual,'values') else best_actual,
                 best_pred,
                 alpha=0.15, color=colors[best_name], label='Error gap')
ax2.set_title(f"Best model: {best_name} — zoomed in", fontsize=12, fontweight='bold')
ax2.set_ylabel("Weekly Sales ($)")
ax2.legend(fontsize=9)
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_: f'${v:,.0f}'))

# ── Bottom: MAE bar chart ────────────────────────────────────
ax3 = axes[2]
model_names = [n for n,_ in ranked]
mae_values  = [s['mae'] for _,s in ranked]
bar_colors  = [colors[n] for n in model_names]
bars = ax3.bar(model_names, mae_values, color=bar_colors, width=0.5, edgecolor='none')
ax3.set_title("MAE comparison — lower is better", fontsize=12, fontweight='bold')
ax3.set_ylabel("MAE ($)")
ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_: f'${v:,.0f}'))
for bar, val in zip(bars, mae_values):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000,
             f'${val:,.0f}', ha='center', va='bottom', fontsize=9, fontweight='500')

plt.tight_layout(pad=3)
plt.savefig("results/half_split_comparison.png", dpi=150)
plt.show()
print("\nChart saved to results/half_split_comparison.png")