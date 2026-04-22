# Walmart Demand Forecasting System

A complete demand forecasting pipeline built on real Walmart retail data.
Trains 6 machine learning models, compares accuracy across 45 stores,
and serves predictions via a REST API.

---

## Project overview

**Problem:** Retail stores need accurate weekly sales forecasts to plan
inventory, staff, and budgets. Under-forecasting causes stockouts.
Over-forecasting causes waste.

**Solution:** A multi-model forecasting system that automatically selects
the best algorithm based on forecast horizon and season.

**Dataset:** 143 weeks of Walmart Store 1 sales data (Feb 2010 – Oct 2012)
covering 45 stores with external features including holiday flags,
temperature, fuel price, CPI, and unemployment.

---

## Results

| Model | MAE (12-week test) | Best for |
|---|---|---|
| XGBoost | $41,376 | Short horizon (≤12 weeks) |
| Random Forest | $47,085 | Long horizon (12+ weeks) |
| ARIMA | $59,013 | Simple baseline, no extra features |
| Neural Network | $67,721 | Future use — needs more data |
| ARIMAX | $65,983 | Extra info hurt linear model |
| Prophet | $162,877 | Holiday windows only |

**Key finding:** XGBoost won on 12-week forecasts. Random Forest won on
72-week forecasts and across 44% of all 45 stores. More features + smarter
algorithm consistently outperforms classical statistical methods.

---

## Project structure
walmart-forecast/
├── data/
│   └── walmart.csv
├── src/
│   ├── explore.py              # EDA and visualisation
│   ├── train_arima.py          # ARIMA model
│   ├── train_prophet.py        # Prophet model
│   ├── train_lstm.py           # Neural network model
│   ├── train_tree_models.py    # XGBoost + Random Forest
│   ├── train_arimax.py         # ARIMAX comparison
│   ├── compare.py              # 3-model comparison chart
│   ├── all_stores_compare.py   # All 45 stores comparison
│   ├── half_split_comparison.py# Rigorous half-split validation
│   └── forecast_future.py      # Real future forecast
├── app/
│   └── api.py                  # FastAPI REST endpoint
├── results/
│   ├── walmart_forecasting_report.html
│   ├── future_forecast.csv
│   └── *.png                   # All charts
└── README.md

---

## How to run

### 1. Install dependencies

```bash
pip install pandas numpy matplotlib scikit-learn statsmodels prophet xgboost fastapi uvicorn
```

### 2. Run any model

```bash
python train_arima.py
python train_tree_models.py
python all_stores_compare.py
```

### 3. Start the API

```bash
uvicorn app.api:app --reload
```

### 4. Make a forecast request

```bash
curl -X POST http://127.0.0.1:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{"store_id": 1, "weeks": 12}'
```

Or open `http://127.0.0.1:8000/docs` for the interactive UI.

---

## Key insights

**1. Features beat algorithms.** XGBoost with 12 engineered features
outperformed ARIMA by $17,637/week — not because XGBoost is smarter,
but because it had more information. ARIMA with extra features (ARIMAX)
actually got worse, proving the model must be capable of using the data.

**2. No single model wins everywhere.** XGBoost won on Store 1 short-term.
Random Forest won across 45 stores long-term. Prophet failed on 72-week
horizons but would win during holiday windows. Model selection depends
on context, not just accuracy metrics.

**3. Backtesting is not forecasting.** All evaluation was backtested on
held-out weeks. The true forecast (future_forecast.py) predicts weeks
with no ground truth, which is the real production use case.

---

## Technologies used

- **pandas / numpy** — data loading and feature engineering
- **statsmodels** — ARIMA and ARIMAX
- **prophet** — seasonal forecasting
- **scikit-learn** — Neural Network, Random Forest, evaluation metrics
- **xgboost** — gradient boosting model
- **matplotlib** — all visualisations
- **FastAPI / uvicorn** — REST API layer

---

## Client report

Open `results/walmart_forecasting_report.html` in any browser for the
full client-grade analysis including EDA, model comparison, interpretability
tradeoffs, failure modes, and strategic recommendations.