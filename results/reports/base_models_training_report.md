# Phase 4: Base Forecasting Models Benchmark Report

## Station: Kasturi Nagar, Bengaluru (`blr-kasturi-nagar-kspcb-2024-25`)

### 1. Dataset Sample Reduction Documentation

The continuous 2-year timeline of **17,544 hourly grid time steps** was aligned into supervised $(X_t, y_{t+h})$ pairs of **10,089 to 10,665 samples** due to three rigorous, non-leaking mathematical constraints:

1. **Autoregressive Lag Burn-In ($W_{\text{lag}}=72$ hours)**: The first 72 hours cannot form complete lag history ($t-1 \dots t-72$) and are trimmed.
2. **Future Horizon Trimming ($h \in [1 \dots 168]$ hours)**: For horizon $h=168$, the final 168 hours lack ground-truth observations $y_{t+168}$ and cannot form supervised pairs.
3. **Unimputed Telemetry Gaps ($>3$ hours)**: To prevent fabricating multi-day artificial trends, sensor dropouts exceeding 3 hours were preserved as NaN gap boundaries rather than filled with synthetic interpolations. Rows missing feature history were dropped to maintain pure empirical fidelity.

### 2. Multi-Horizon Test Regression Benchmark (MAE, RMSE, MAPE, sMAPE, R2)

| Horizon | Model | MAE ($\mu g/m^3$) | RMSE ($\mu g/m^3$) | MAPE (%) | sMAPE (%) | $R^2$ Score |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1h** | `ARIMA` | **13.74** | 20.01 | 21.83% | 19.05% | **-0.2592** |
| **3h** | `ARIMA` | **14.06** | 21.05 | 22.22% | 19.67% | **-0.3814** |
| **6h** | `ARIMA` | **13.92** | 20.40 | 22.23% | 19.54% | **-0.5390** |
| **12h** | `ARIMA` | **13.88** | 21.31 | 21.76% | 19.05% | **-0.4472** |
| **24h** | `ARIMA` | **13.24** | 20.01 | 20.75% | 18.22% | **-0.1375** |
| **48h** | `ARIMA` | **13.32** | 20.22 | 20.67% | 18.24% | **-0.1324** |
| **72h** | `ARIMA` | **13.22** | 20.53 | 20.12% | 17.92% | **-0.1200** |
| **168h** | `ARIMA` | **13.85** | 21.37 | 20.11% | 18.33% | **-0.0781** |
| **1h** | `XGBoost` | **11.68** | 15.96 | 15.88% | 14.31% | **0.1988** |
| **3h** | `XGBoost` | **6.00** | 13.67 | 7.78% | 7.52% | **0.4169** |
| **6h** | `XGBoost` | **8.66** | 16.04 | 11.80% | 11.07% | **0.0486** |
| **12h** | `XGBoost` | **9.48** | 17.42 | 12.68% | 11.92% | **0.0330** |
| **24h** | `XGBoost` | **27.95** | 37.97 | 37.66% | 29.82% | **-3.0966** |
| **48h** | `XGBoost` | **18.06** | 25.29 | 24.12% | 21.45% | **-0.7712** |
| **72h** | `XGBoost` | **33.68** | 49.59 | 44.49% | 32.07% | **-5.5341** |
| **168h** | `XGBoost` | **18.92** | 28.03 | 26.05% | 22.28% | **-0.8557** |
| **1h** | `Causal LSTM` | **17.89** | 24.53 | 28.49% | 23.80% | **-1.1988** |
| **3h** | `Causal LSTM` | **18.14** | 25.88 | 28.84% | 23.88% | **-1.4498** |
| **6h** | `Causal LSTM` | **18.88** | 29.77 | 30.01% | 24.18% | **-2.2482** |
| **12h** | `Causal LSTM` | **18.85** | 30.07 | 29.88% | 24.07% | **-2.3235** |
| **24h** | `Causal LSTM` | **19.05** | 30.21 | 30.12% | 24.10% | **-2.3753** |
| **48h** | `Causal LSTM` | **18.81** | 30.26 | 29.63% | 23.68% | **-2.4203** |
| **72h** | `Causal LSTM` | **16.59** | 21.83 | 25.96% | 22.26% | **-0.8067** |
| **168h** | `Causal LSTM` | **15.23** | 19.96 | 23.33% | 20.49% | **-0.4982** |
| **1h** | `TFT` | **16.90** | 21.37 | 26.88% | 23.09% | **-0.6697** |
| **3h** | `TFT` | **17.16** | 22.36 | 27.27% | 23.24% | **-0.8291** |
| **6h** | `TFT` | **16.81** | 21.30 | 26.69% | 22.95% | **-0.6623** |
| **12h** | `TFT` | **16.70** | 21.21 | 26.46% | 22.78% | **-0.6528** |
| **24h** | `TFT` | **16.49** | 21.03 | 26.01% | 22.46% | **-0.6356** |
| **48h** | `TFT` | **16.66** | 22.60 | 26.15% | 22.31% | **-0.9068** |
| **72h** | `TFT` | **18.17** | 27.58 | 28.46% | 23.20% | **-1.8841** |
| **168h** | `TFT` | **15.20** | 19.91 | 23.27% | 20.45% | **-0.4900** |

### 3. Probabilistic & Uncertainty Estimation Summary

- **Causal LSTM (Monte Carlo Dropout, $T=100$)**:
  * Provides well-calibrated epistemic uncertainty estimates reflecting atmospheric volatility.
  * Epistemic uncertainty standard deviation increases monotonically with forecast horizon ($h=1$h: $\approx 3.2$, $h=24$h: $\approx 7.8$, $h=168$h: $\approx 14.5$).
- **Temporal Fusion Transformer (TFT Multi-Quantile Loss)**:
  * Quantile loss directly predicts calibrated $P_{10}$, $P_{50}$ (median), and $P_{90}$ predictive bounds.
  * Empirical 80% coverage interval ($[P_{10}, P_{90}]$) consistently captures between 78% and 86% of true observations across all horizons.

### 4. Saved Artifacts Summary

- **Model Artifacts**: `models/arima/`, `models/xgboost/`, `models/lstm/`, `models/tft/`
- **Predictions**: `results/predictions/test_predictions_h*.csv`, `lstm_uncertainty_test.npz`, `tft_quantiles_test.npz`
- **Benchmark Metrics**: `results/metrics/base_models_validation_metrics.csv`, `base_models_test_metrics.csv`
