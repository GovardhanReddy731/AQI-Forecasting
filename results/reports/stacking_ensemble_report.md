# Phase 5: Leakage-Safe Ridge Stacking Ensemble Report

## Station: Kasturi Nagar, Bengaluru (`blr-kasturi-nagar-kspcb-2024-25`)

### 1. Stacking Meta-Learner Methodology & Non-Leakage Architecture

The Stacking Ensemble combines diverse forecasting paradigms:
1. **Statistical Auto-Regression**: ARIMA/SARIMA capturing linear temporal autocorrelations.
2. **Gradient Boosted Decision Trees**: Direct multi-step XGBoost regressors modeling non-linear tabular feature interactions.
3. **Causal Recurrent Sequence Modeling**: Multi-layer causal LSTM capturing temporal dynamics with MC Dropout uncertainty.
4. **Multi-Head Self-Attention Transformer**: TFT capturing long-range multi-scale attention with multi-quantile heads.

**Strict Temporal Non-Leakage Guarantee**:
- **Level-0 Training**: Base models trained strictly on chronological training partition ($t \le 2025\text{-}05\text{-}18$).
- **Level-1 Meta-Training**: Ridge meta-learners fitted strictly on out-of-fold validation partition ($2025\text{-}05\text{-}18 < t \le 2025\text{-}08\text{-}30$). Zero test data was used for weight optimization.
- **Out-of-Sample Evaluation**: Final blended ensemble evaluated strictly on held-out test partition ($2025\text{-}08\text{-}30 < t \le 2025\text{-}12\text{-}31$).

### 2. Learned Horizon-Specific Blending Weights

| Horizon | Intercept | $\beta_{\text{ARIMA}}$ | $\beta_{\text{XGBoost}}$ | $\beta_{\text{LSTM}}$ | $\beta_{\text{TFT}}$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1h** | 15.279 | -0.0000 | 0.6738 | 0.0479 | 0.0000 |
| **3h** | 35.244 | -0.0345 | 0.4530 | 0.0530 | -0.0726 |
| **6h** | 11.220 | 0.0703 | 0.7990 | 0.0181 | -0.1028 |
| **12h** | 13.473 | 0.0650 | 0.5873 | 0.0420 | 0.0000 |
| **24h** | 17.410 | 0.3431 | 0.1474 | 0.0837 | 0.0000 |
| **48h** | 158.430 | -1.2474 | 0.6058 | 0.0477 | -0.5425 |
| **72h** | -124.300 | 1.8014 | 0.6567 | 0.0884 | -0.0302 |
| **168h** | 113.383 | 0.2050 | -0.1087 | 0.0000 | -0.7062 |

### 3. Consolidated Multi-Horizon Benchmark Table

| Horizon | Model | MAE ($\mu g/m^3$) | RMSE ($\mu g/m^3$) | MAPE (%) | sMAPE (%) | $R^2$ Score | Health Acc (%) | Macro F1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1h | `ARIMA` | 13.77 | 20.51 | 21.70% | 18.99% | -0.2656 | 96.0% | 0.1632 |
| 1h | `XGBoost` | 11.64 | 16.17 | 15.78% | 14.23% | 0.2133 | 93.2% | 0.4087 |
| 1h | `LSTM` | 17.55 | 25.31 | 27.95% | 23.16% | -0.9264 | 94.6% | 0.1713 |
| 1h | `TFT` | 16.42 | 22.24 | 26.06% | 22.29% | -0.4885 | 96.0% | 0.1632 |
| 1h | **Ridge Stacking Ensemble** | 6.38 | 11.96 | 8.62% | 8.33% | 0.5697 | 96.2% | 0.2445 |
| 3h | `ARIMA` | 14.14 | 21.70 | 22.16% | 19.69% | -0.4046 | 94.9% | 0.2042 |
| 3h | `XGBoost` | 5.97 | 14.45 | 7.61% | 7.37% | 0.3770 | 94.2% | 0.3389 |
| 3h | `LSTM` | 17.90 | 27.06 | 28.38% | 23.25% | -1.1842 | 94.5% | 0.1620 |
| 3h | `TFT` | 16.82 | 23.74 | 26.65% | 22.51% | -0.6811 | 95.4% | 0.1628 |
| 3h | **Ridge Stacking Ensemble** | 7.76 | 16.03 | 9.86% | 10.50% | 0.2336 | 96.1% | 0.1800 |
| 6h | `ARIMA` | 13.98 | 20.94 | 22.15% | 19.53% | -0.5938 | 94.8% | 0.1846 |
| 6h | `XGBoost` | 8.48 | 16.64 | 11.44% | 10.77% | -0.0061 | 94.6% | 0.2995 |
| 6h | `LSTM` | 18.64 | 32.01 | 29.97% | 23.40% | -2.7239 | 94.6% | 0.1621 |
| 6h | `TFT` | 15.88 | 21.03 | 25.54% | 21.77% | -0.6079 | 96.6% | 0.1638 |
| 6h | **Ridge Stacking Ensemble** | 5.60 | 14.73 | 7.30% | 7.29% | 0.2111 | 96.2% | 0.2854 |
| 12h | `ARIMA` | 13.93 | 21.98 | 21.51% | 18.93% | -0.4908 | 95.3% | 0.1628 |
| 12h | `XGBoost` | 9.59 | 18.20 | 12.73% | 11.94% | -0.0223 | 90.4% | 0.2897 |
| 12h | `LSTM` | 18.75 | 32.85 | 29.65% | 23.26% | -2.3289 | 95.1% | 0.1625 |
| 12h | `TFT` | 15.93 | 21.87 | 25.18% | 21.59% | -0.4751 | 97.0% | 0.1642 |
| 12h | **Ridge Stacking Ensemble** | 6.46 | 16.18 | 8.12% | 8.52% | 0.1919 | 97.7% | 0.3239 |
| 24h | `ARIMA` | 13.02 | 20.32 | 19.94% | 17.70% | -0.1331 | 96.9% | 0.2131 |
| 24h | `XGBoost` | 25.97 | 36.04 | 34.54% | 28.00% | -2.5661 | 69.5% | 0.1665 |
| 24h | `LSTM` | 19.17 | 32.10 | 29.78% | 23.47% | -1.8298 | 93.8% | 0.1613 |
| 24h | `TFT` | 15.87 | 22.22 | 24.53% | 21.25% | -0.3560 | 97.0% | 0.1641 |
| 24h | **Ridge Stacking Ensemble** | 8.84 | 18.47 | 11.02% | 11.78% | 0.0635 | 97.0% | 0.1641 |
| 48h | `ARIMA` | 12.78 | 20.22 | 19.22% | 17.23% | -0.1151 | 97.2% | 0.1643 |
| 48h | `XGBoost` | 17.83 | 25.49 | 23.28% | 20.95% | -0.7725 | 77.8% | 0.1509 |
| 48h | `LSTM` | 18.89 | 33.48 | 29.07% | 22.69% | -2.0582 | 94.2% | 0.1679 |
| 48h | `TFT` | 16.20 | 24.99 | 24.80% | 20.97% | -0.7042 | 96.5% | 0.1637 |
| 48h | **Ridge Stacking Ensemble** | 8.90 | 19.65 | 10.98% | 11.66% | -0.0538 | 95.2% | 0.1627 |
| 72h | `ARIMA` | 12.76 | 20.57 | 19.07% | 17.13% | -0.1191 | 97.5% | 0.1645 |
| 72h | `XGBoost` | 30.92 | 46.49 | 40.96% | 30.11% | -4.7191 | 66.2% | 0.1346 |
| 72h | `LSTM` | 16.08 | 23.75 | 24.51% | 20.96% | -0.4930 | 95.6% | 0.1629 |
| 72h | `TFT` | 15.82 | 24.58 | 24.08% | 20.52% | -0.5986 | 96.8% | 0.1640 |
| 72h | **Ridge Stacking Ensemble** | 18.34 | 30.46 | 23.53% | 19.72% | -1.4552 | 73.0% | 0.1406 |
| 168h | `ARIMA` | 13.30 | 21.21 | 18.77% | 17.34% | -0.0543 | 96.4% | 0.1636 |
| 168h | `XGBoost` | 19.74 | 28.73 | 27.12% | 23.13% | -0.9339 | 84.4% | 0.1542 |
| 168h | `LSTM` | 15.20 | 22.33 | 22.09% | 19.70% | -0.1682 | 96.4% | 0.1636 |
| 168h | `TFT` | 15.14 | 22.25 | 21.98% | 19.64% | -0.1592 | 96.4% | 0.1636 |
| 168h | **Ridge Stacking Ensemble** | 14.49 | 23.09 | 17.82% | 19.51% | -0.2491 | 96.4% | 0.1636 |

### 4. Saved Ensemble Artifacts

- **Meta-Models**: `models/ensemble/ridge_meta_models.joblib`, `models/ensemble/base_model_names.joblib`, `models/ensemble/ensemble_weights.json`
- **Predictions**: `results/predictions/ensemble_test_predictions.csv`
- **Consolidated Benchmark**: `results/metrics/benchmark_results.csv`
