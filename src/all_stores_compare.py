import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ── Load full dataset (all 45 stores) ───────────────────────
df = pd.read_csv("data/walmart.csv")
df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
df = df.sort_values(['Store', 'Date']).reset_index(drop=True)

stores     = sorted(df['Store'].unique())
results    = []

print(f"Running comparison across {len(stores)} stores...")
print("This will take 3–5 minutes. Progress shown below.\n")

for store_id in stores:
    try:
        # ── Get one store's data ─────────────────────────────
        s = df[df['Store'] == store_id].reset_index(drop=True)

        # ── Feature engineering ──────────────────────────────
        s['Week']      = s['Date'].dt.isocalendar().week.astype(int)
        s['Month']     = s['Date'].dt.month
        s['Year']      = s['Date'].dt.year
        s['Lag_1']     = s['Weekly_Sales'].shift(1)
        s['Lag_2']     = s['Weekly_Sales'].shift(2)
        s['Lag_4']     = s['Weekly_Sales'].shift(4)
        s['Rolling_4'] = s['Weekly_Sales'].shift(1).rolling(4).mean()
        s = s.dropna()

        # ── Split ────────────────────────────────────────────
        train = s[:-12]
        test  = s[-12:]

        FEATURES = ['Week','Month','Year','Holiday_Flag',
                    'Temperature','Fuel_Price','CPI','Unemployment',
                    'Lag_1','Lag_2','Lag_4','Rolling_4']

        # ── ARIMA ────────────────────────────────────────────
        arima_model = ARIMA(train['Weekly_Sales'], order=(5,1,0)).fit()
        arima_pred  = arima_model.forecast(steps=12)
        arima_mae   = mean_absolute_error(test['Weekly_Sales'], arima_pred)

        # ── XGBoost ──────────────────────────────────────────
        xgb_model = xgb.XGBRegressor(
            n_estimators=300, learning_rate=0.05,
            max_depth=6, random_state=42, verbosity=0
        )
        xgb_model.fit(train[FEATURES], train['Weekly_Sales'])
        xgb_pred = xgb_model.predict(test[FEATURES])
        xgb_mae  = mean_absolute_error(test['Weekly_Sales'], xgb_pred)

        # ── Random Forest ────────────────────────────────────
        rf_model = RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=42
        )
        rf_model.fit(train[FEATURES], train['Weekly_Sales'])
        rf_pred = rf_model.predict(test[FEATURES])
        rf_mae  = mean_absolute_error(test['Weekly_Sales'], rf_pred)

        # ── Record winner ────────────────────────────────────
        maes   = {'ARIMA': arima_mae, 'XGBoost': xgb_mae, 'Random Forest': rf_mae}
        winner = min(maes, key=maes.get)

        results.append({
            'Store':         store_id,
            'ARIMA_MAE':     int(arima_mae),
            'XGBoost_MAE':   int(xgb_mae),
            'RF_MAE':        int(rf_mae),
            'Winner':        winner
        })

        print(f"  Store {store_id:>2} — ARIMA: ${arima_mae:>8,.0f} | "
              f"XGBoost: ${xgb_mae:>8,.0f} | "
              f"RF: ${rf_mae:>8,.0f} | Winner: {winner}")

    except Exception as e:
        print(f"  Store {store_id} — skipped ({e})")

# ── Build results dataframe ──────────────────────────────────
results_df = pd.DataFrame(results)
results_df.to_csv("results/all_stores_comparison.csv", index=False)

# ── Print summary ────────────────────────────────────────────
print("\n" + "="*55)
print("FINAL SUMMARY — ALL 45 STORES")
print("="*55)
print(f"Average ARIMA MAE:         ${results_df['ARIMA_MAE'].mean():>10,.0f}")
print(f"Average XGBoost MAE:       ${results_df['XGBoost_MAE'].mean():>10,.0f}")
print(f"Average Random Forest MAE: ${results_df['RF_MAE'].mean():>10,.0f}")

print("\nWin count per model:")
win_counts = results_df['Winner'].value_counts()
for model, count in win_counts.items():
    pct = count / len(results_df) * 100
    print(f"  {model:<16} {count:>2} stores ({pct:.0f}%)")

# ── Plot 1: MAE per store (grouped bar) ──────────────────────
fig, axes = plt.subplots(2, 1, figsize=(16, 12))

x     = np.arange(len(results_df))
width = 0.28

axes[0].bar(x - width, results_df['ARIMA_MAE'],   width, label='ARIMA',         color='#888780')
axes[0].bar(x,         results_df['XGBoost_MAE'], width, label='XGBoost',       color='#1D9E75')
axes[0].bar(x + width, results_df['RF_MAE'],      width, label='Random Forest', color='#7F77DD')
axes[0].set_title("MAE per store — all 45 Walmart stores", fontsize=13, fontweight='bold')
axes[0].set_xlabel("Store ID")
axes[0].set_ylabel("MAE ($)")
axes[0].set_xticks(x)
axes[0].set_xticklabels(results_df['Store'], fontsize=7)
axes[0].legend()
axes[0].yaxis.set_major_formatter(
    plt.FuncFormatter(lambda v, _: f'${v:,.0f}')
)

# ── Plot 2: Win count pie chart ───────────────────────────────
win_counts = results_df['Winner'].value_counts()
colors_pie = {'XGBoost': '#1D9E75', 'Random Forest': '#7F77DD', 'ARIMA': '#888780'}
pie_colors = [colors_pie.get(m, '#ccc') for m in win_counts.index]

axes[1].pie(
    win_counts.values,
    labels=[f"{m}\n{c} stores" for m, c in win_counts.items()],
    colors=pie_colors,
    autopct='%1.0f%%',
    startangle=90,
    textprops={'fontsize': 11}
)
axes[1].set_title("Which model won most stores?", fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig("results/all_stores_comparison.png", dpi=150)
plt.show()
print("\nCharts saved to results/all_stores_comparison.png")
print("CSV saved to results/all_stores_comparison.csv")