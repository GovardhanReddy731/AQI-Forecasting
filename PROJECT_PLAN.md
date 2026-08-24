# PROJECT_PLAN.md
# Research Project: An Explainable Ensemble AI Framework for Air Quality Index Forecasting with Health Risk Classification and Anomaly Detection

## 1. Executive Summary & Research Objectives

This document specifies the research design, mathematical formulation, model architecture, evaluation protocols, and phased roadmap for an explainable ensemble artificial intelligence framework dedicated to **Air Quality Index (AQI) forecasting**.

### Core Objectives:
1. **Primary Forecasting Target**: Direct multi-horizon forecasting of the **Operational Hourly AQI Target** across 8 distinct temporal horizons: **1h, 3h, 6h, 12h, 24h, 48h, 72h, and 168h (7 days)**.
2. **Pollutant & Meteorological Predictor Inputs**: Multi-pollutant concentrations ($\text{PM}_{2.5}, \text{PM}_{10}, \text{NO}_2, \text{SO}_2, \text{CO}, \text{O}_3, \text{NH}_3$, and $\text{Pb}$ if available at station), meteorological parameters (temperature, relative humidity, wind speed, wind direction components), historical operational AQI lags, rolling statistics, and cyclical temporal encodings.
3. **Target Terminology & Ground Truth Distinction**:
   - **Official CPCB AQI**: Calculated strictly using official pollutant-specific averaging durations (24h for $\text{PM}_{2.5}, \text{PM}_{10}, \text{NO}_2, \text{SO}_2, \text{NH}_3, \text{Pb}$; 8h for $\text{CO}, \text{O}_3$), piecewise linear interpolation on CPCB breakpoint tables, and official CPCB validity constraints ($\ge 3$ valid pollutants, at least one being $\text{PM}_{2.5}$ or $\text{PM}_{10}$).
   - **Operational Hourly AQI Target**: Continuous hourly forecasting target constructed for ML/DL regression modeling. It is strictly distinguished from and not presented as identical to the official CPCB reporting procedure.
4. **Strict Temporal Causality & Non-Leakage**: For any forecast horizon $h \ge 1$ predicting $\text{AQI}_{t+h}$, all input features $X_t$ are constructed **exclusively from information available at or before time $t$ ($t' \le t$)**. Future information ($t' > t$) is strictly inaccessible.
5. **Model Architecture**: Comparative evaluation of Naive persistence baselines, classical time series (ARIMA/SARIMA with validation-guided order selection), gradient boosting (XGBoost), sequence deep learning (Causal Multi-Layer LSTM with Monte Carlo Dropout), and attention-based architecture (Temporal Fusion Transformer - TFT), combined via a leakage-safe **Ridge Regression stacking meta-learner** trained on out-of-fold/validation predictions.
6. **Interpretability & Trust (XAI)**: Global and summary feature attribution using SHAP (TreeExplainer / Kernel SHAP) and local instance explanations using LIME, focused primarily on AQI prediction drivers.
7. **Primary Anomaly Detection**: Unsupervised multivariate Isolation Forest operating on observed/current multi-pollutant and AQI measurements, followed by a secondary multi-signal contextual classifier outputting:
   - `likely sensor/data-quality anomaly`
   - `likely atmospheric pollution event`
   - `uncertain anomaly`
   *(Forecast residual anomaly analysis is supported as an optional, secondary diagnostic).*
8. **Public Health Risk Governance**: Automated CPCB 6-tier health risk classification with general public-health guidance segmented for the **General Population** and **Potentially Sensitive Groups**.
9. **Separate Evaluation Metrics**:
   - **AQI Regression Forecasting**: MAE, RMSE, MAPE, sMAPE, $R^2$ evaluated per model and horizon.
   - **Derived Health-Risk Classification**: Accuracy, Macro F1, Precision, Recall, Confusion Matrix (strictly distinguished from regression accuracy).
10. **Deployment & Interface**: FastAPI REST service and an interactive Streamlit dashboard.

---

## 2. End-to-End System Architecture

```
[ Real Bengaluru CAAQMS Station Data ]
  (PM2.5, PM10, NO2, SO2, CO, O3, NH3, [Pb], Temp, RH, WS, WD)
               │
               ▼
[ Station Selection Audit & Ingestion ]
  (Evaluate candidate stations: coverage, missingness, pollutant completeness)
               │
               ▼
[ Integrity Validation & Physical Sanity Checks ]
               │
               ▼
[ Preprocessing & Spike-Preserving Gap Imputation ]
               │
               ▼
[ Target Construction & CPCB Verification ]
  ├── 1. Official CPCB AQI Calculation (Ground-truth verification & reporting)
  └── 2. Operational Hourly AQI Target Construction (Continuous ML/DL Target)
               │
               ▼
[ Feature Engineering (Strictly t' <= t) ]
  ├── Pollutant & AQI Lags (t-1 ... t-72)
  ├── Backward Rolling Statistics (6h, 12h, 24h, 72h)
  ├── Cyclical Temporal Encodings (Hour, Day, Month)
  └── Meteorological Dynamics (U/V Wind Vectors, Ventilation Index)
               │
               ▼
[ Chronological Train / Validation / Test Split (e.g., 70% / 15% / 15%) ]
  (No random split, no SMOTE, strictly chronological with isolated scaling)
               │
  ┌────────────┼────────────┬────────────┬────────────┐
  ▼            ▼            ▼            ▼            ▼
[Naive]     [ARIMA]     [XGBoost]   [Causal LSTM]   [TFT]
Persistence  SARIMA       Direct       Unidirectional Multi-Horizon
Baseline    Val-guided   Multi-Step    + MC Dropout    Quantile
  │            │            │            │            │
  └────────────┴────────────┼────────────┴────────────┘
                            │
                            ▼
          [ Individual Model Evaluation (MAE, RMSE, MAPE, sMAPE, R²) ]
          [ Across 8 Horizons: 1h, 3h, 6h, 12h, 24h, 48h, 72h, 168h ]
                            │
                            ▼
          [ Leakage-Safe Out-of-Fold / Validation Predictions ]
                            │
                            ▼
          [ Ridge Regression Stacking Meta-Learner ]
                            │
                            ▼
          [ Final Ensemble Multi-Horizon AQI Forecast ]
                            │
      ┌─────────────────────┼─────────────────────┐
      ▼                     ▼                     ▼
[ Uncertainty Est. ]  [ Explainability ]   [ Primary Anomaly Detection ]
 MC Dropout Bands       SHAP Global/Force    Observed Pollutant & AQI data ->
 TFT Quantile Bounds    LIME Local Points    Isolation Forest + Secondary
 Residual Intervals    (AQI Drivers)         Multi-Signal Categorization
      │                     │                (Optional: Residual Analysis)
      └─────────────────────┼─────────────────────┘
                            │
                            ▼
      [ Derived CPCB Health Risk Classification & Public Advisories ]
        (Evaluated on Accuracy, Macro F1, Precision, Recall, Confusion Matrix)
        (General Population vs. Sensitive Groups)
                            │
               ┌────────────┴────────────┐
               ▼                         ▼
      [ FastAPI REST Backend ]   [ Streamlit Dashboard ]
```

---

## 3. Methodological Specifications & Formulations

### 3.1 Pollutant Coverage & Missingness Rules
- **Candidate Pollutants**: $\text{PM}_{2.5}, \text{PM}_{10}, \text{NO}_2, \text{SO}_2, \text{CO}, \text{O}_3, \text{NH}_3$, and $\text{Pb}$ (if measured).
- **No Silent Substitution**: If a pollutant is unmonitored at the selected station, it is documented explicitly. No surrogate pollutant is substituted in place of missing criteria pollutants.
- **CPCB Validity Compliance**: Official AQI calculation requires at least 3 criteria pollutants with at least one particulate matter ($\text{PM}_{2.5}$ or $\text{PM}_{10}$). If criteria are not met for a specific timestamp, the official AQI is marked invalid for that period.

### 3.2 Target Distinction: Official CPCB AQI vs. Operational Hourly AQI Target

#### 1. Official CPCB AQI Calculation (Ground Truth & Benchmark Verification)
Calculated strictly via piecewise linear interpolation on official CPCB breakpoints:
$$I_p = I_{low} + \frac{I_{high} - I_{low}}{B_{high} - B_{low}} \cdot (C_p - B_{low})$$
where $C_p$ adheres strictly to official averaging periods:
- **24-hour truncated rolling average** for $\text{PM}_{2.5}, \text{PM}_{10}, \text{NO}_2, \text{SO}_2, \text{NH}_3, \text{Pb}$.
- **8-hour truncated rolling average** for $\text{CO}, \text{O}_3$.
- Overall official AQI: $AQI_{\text{official}} = \max(I_1, I_2, \dots, I_p)$ subject to $\ge 3$ valid pollutants with $\ge 1$ PM.

#### 2. Operational Hourly AQI Forecasting Target
For the machine learning and deep learning models:
- Target $y_{t+h}$ is the continuous operational hourly AQI index at future time $t+h$.
- It is predicted as:
  $$\hat{y}_{t+h} = f_h(X_t) \quad \text{for } h \in \{1, 3, 6, 12, 24, 48, 72, 168\}$$
- Multi-pollutant concentrations ($\text{PM}_{2.5}, \text{PM}_{10}, \text{NO}_2, \text{SO}_2, \text{CO}, \text{O}_3, \text{NH}_3$) and meteorological variables serve as exogenous predictor features in $X_t$.

### 3.3 Non-Leakage Temporal Feature Invariant
For any sample at time $t$ predicting horizon $t+h$:
$$X_t = \phi(\{ \text{AQI}_{t'}, \text{Pollutants}_{t'}, \text{Weather}_{t'}, \text{TimeFeatures}_{t'} \}_{t' \le t})$$
- Strictly no forward-looking rolling windows (e.g. `center=True` is prohibited).
- Lags are strictly backward-indexed $t, t-1, t-2, \dots, t-K$.
- Scaling parameters $(\mu_{\text{train}}, \sigma_{\text{train}})$ are computed exclusively on the chronological training split and applied forward without re-estimation on validation/test.

---

## 4. Forecasting Model Specifications

| Model Class | Algorithm | Configuration & Role | Multi-Horizon Strategy |
| :--- | :--- | :--- | :--- |
| **Baseline** | Naive / Seasonal Naive | Persistence: $\hat{y}_{t+h} = y_t$; Diurnal: $\hat{y}_{t+h} = y_{t+h-24}$ | Direct copy of historical anchor |
| **Statistical** | ARIMA / SARIMA | Validation-guided $(p, d, q) \times (P, D, Q)_s$ order selection | Multi-step recursive dynamic forecast |
| **Gradient Boosting** | XGBoost Regressor | Tree-based gradient boosting with depth, subsample, learning rate tuning | Direct multi-model architecture ($h$ separate regressors) |
| **Deep Recurrent** | Causal Multi-Layer LSTM | Unidirectional LSTM with sequence window $W$, dropout, and MC Dropout at inference | Multi-step sequence output / Direct dense output head |
| **Attention / Transformer**| Temporal Fusion Transformer (TFT)| PyTorch-Forecasting TFT with Variable Selection Networks & Quantile Loss | Multi-horizon joint quantile output ($P_{10}, P_{50}, P_{90}$) |
| **Stacking Meta-Learner** | Ridge Regression | Constrained $L_2$-regularized linear meta-learner on out-of-fold base predictions | Horizon-specific linear meta-models |

---

## 5. Anomaly Detection, Explainability & Public Health Framework

### 5.1 Primary Anomaly Detection Architecture
- **Primary Domain**: Operates directly on observed/current multi-pollutant concentrations ($\text{PM}_{2.5}, \text{PM}_{10}, \text{NO}_2, \text{SO}_2, \text{CO}, \text{O}_3, \text{NH}_3$) and AQI time-series.
- **Stage 1 (Statistical Outlier Flagging)**: Multivariate Isolation Forest detects multidimensional outliers $s_t \in \{-1, +1\}$.
- **Stage 2 (Multi-Signal Contextual Classification)**:
  Anomalous observations are evaluated across:
  1. *Physical Pollutant Coherence*: $\text{PM}_{2.5} \le \text{PM}_{10}$; ratio $\text{PM}_{2.5}/\text{PM}_{10} \in [0.1, 0.95]$; concurrent combustion indicators ($\text{NO}_2, \text{CO}, \text{SO}_2$).
  2. *Temporal Dynamics*: Single-step unphysical spikes ($> 300\mu g/m^3$ in 1 hour) or stuck flatlines (zero variance across 6+ hours) vs. smooth multi-hour exponential buildups.
  3. *Meteorological Context*: Low wind speed ($<1.5 m/s$) and stagnation supporting genuine atmospheric accumulation vs. anomalous spikes during high wind ventilation ($>6 m/s$).
  4. *Physical Instrument Range*: Violations of sensor bounds ($<0$ or exceeding maximum analyzer limit).
- **Standardized Output Taxonomy**:
  - `likely sensor/data-quality anomaly`
  - `likely atmospheric pollution event`
  - `uncertain anomaly`
- *(Optional Secondary Diagnostic)*: Separate isolation of forecast residual outliers $|\hat{y}_{t+h} - y_{t+h}|$.

### 5.2 Explainable AI (SHAP & LIME)
- **Primary Focus**: Explain which past pollutant concentrations, meteorological factors, or time dynamics drive the predicted AQI at horizon $h$.
- **SHAP (SHapley Additive exPlanations)**:
  - `TreeExplainer` on XGBoost for global feature rankings, summary beeswarm plots, and partial dependence curves.
  - `KernelExplainer` / `DeepExplainer` on sequence models for temporal feature importance attribution.
- **LIME (Local Interpretable Model-agnostic Explanations)**:
  - Local tabular surrogate models explaining individual forecast instances (e.g., severe pollution surge vs. sudden drop).

### 5.3 CPCB Health Risk Classification & Generalized Public Advisories
Mapped directly from forecasted AQI $\hat{y}_{t+h}$ into official CPCB categories:
- **Good (0–50)**: Minimal physical impact; air quality is satisfactory.
- **Satisfactory (51–100)**: Minor breathing discomfort to sensitive individuals.
- **Moderate (101–200)**: Breathing discomfort to people with asthma and heart disease.
- **Poor (201–300)**: Breathing discomfort to most people on prolonged exposure.
- **Very Poor (301–400)**: Respiratory illness on prolonged exposure; pronounced effect on vulnerable groups.
- **Severe (401–500+)**: Affects healthy individuals and seriously impacts those with existing conditions.

*Advisories provide general public-health guidance segmented for General Population and Potentially Sensitive Groups (not personalized medical advice).*

---

## 6. Evaluation Protocols & Metrics

### 6.1 AQI Regression Forecasting Metrics (Evaluated per Model and Horizon)
- **Mean Absolute Error (MAE)**: $\frac{1}{N}\sum |y - \hat{y}|$
- **Root Mean Squared Error (RMSE)**: $\sqrt{\frac{1}{N}\sum (y - \hat{y})^2}$
- **Mean Absolute Percentage Error (MAPE)**: $\frac{100\%}{N}\sum \left|\frac{y - \hat{y}}{y}\right|$
- **Symmetric Mean Absolute Percentage Error (sMAPE)**: $\frac{100\%}{N}\sum \frac{2|y - \hat{y}|}{|y| + |\hat{y}|}$
- **Coefficient of Determination ($R^2$)**: $1 - \frac{\sum (y - \hat{y})^2}{\sum (y - \bar{y})^2}$

### 6.2 Derived Health-Risk Classification Metrics (Evaluated Separately)
Evaluated across CPCB category bins on the test partition:
- **Overall Accuracy**
- **Macro-Averaged F1-Score**
- **Macro-Averaged Precision**
- **Macro-Averaged Recall**
- **Multiclass Confusion Matrix**

*(Classification metrics are strictly evaluated and reported separately from continuous AQI forecasting regression metrics).*

---

## 7. Directory Structure

```
AQI-Forecasting/
│
├── data/
│   ├── raw/                  # Unmodified raw Bengaluru CAAQMS station data
│   ├── interim/              # Cleaned, validated time-series before feature engineering
│   ├── processed/            # Final feature-engineered arrays and chronological splits
│   └── external/             # Official CPCB breakpoint tables & station registry metadata
│
├── notebooks/
│   ├── 01_data_collection.ipynb       # Station audit, missingness ranking & ingestion
│   ├── 02_data_understanding.ipynb    # Data profile, physical validity & candidate audit
│   ├── 03_data_preprocessing.ipynb    # Missing imputation, alignment, spike preservation
│   ├── 04_feature_engineering.ipynb   # Lags, rolling, cyclical & weather features (t' <= t)
│   ├── 05_arima.ipynb                 # Stationarity (ADF), ACF/PACF, validation-guided ARIMA/SARIMA
│   ├── 06_xgboost.ipynb               # XGBoost tuning & multi-horizon direct AQI modeling
│   ├── 07_lstm.ipynb                  # Causal LSTM & MC Dropout modeling
│   ├── 08_tft.ipynb                   # Temporal Fusion Transformer modeling
│   ├── 09_ensemble.ipynb              # Leak-free out-of-fold Ridge stacking
│   ├── 10_xai.ipynb                   # TreeExplainer, Deep/Kernel SHAP, LIME on AQI
│   ├── 11_anomaly_detection.ipynb     # Isolation Forest & 3-tier anomaly classifier
│   └── 12_final_evaluation.ipynb      # Multi-horizon comparison & benchmark synthesis
│
├── src/
│   ├── data/
│   │   ├── data_ingestion.py          # Station data fetcher and loader
│   │   ├── station_selector.py        # Empirical candidate station evaluation & ranking
│   │   ├── preprocessing.py           # Missing value strategies & spike preservation
│   │   └── validation.py              # Schema, physical bounds, and timestamp validation
│   │
│   ├── features/
│   │   └── feature_engineering.py     # Strictly non-leaking lags, rolling stats, cyclical, weather
│   │
│   ├── models/
│   │   ├── naive.py                   # Persistence & seasonal naive baselines
│   │   ├── arima.py                   # ARIMA / SARIMA multi-step forecasting
│   │   ├── xgboost_model.py           # XGBoost direct multi-horizon regressor
│   │   ├── lstm.py                    # Causal Multi-Layer LSTM with MC Dropout
│   │   ├── tft.py                     # Temporal Fusion Transformer implementation
│   │   └── ensemble.py                # Leakage-safe Ridge Stacking Meta-Learner
│   │
│   ├── explainability/
│   │   ├── shap_explainer.py          # Global summary, dependence & local waterfall for AQI
│   │   └── lime_explainer.py          # Local Interpretable Model-agnostic Explanations
│   │
│   ├── anomaly/
│   │   ├── isolation_forest.py        # Multivariate Isolation Forest on observed data
│   │   └── anomaly_classifier.py      # Secondary multi-signal contextual rule engine
│   │
│   ├── health/
│   │   ├── aqi_calculator.py          # Official CPCB sub-index calculation & operational target
│   │   ├── risk_classifier.py         # 6-tier CPCB category mapper
│   │   └── advisories.py              # General public & sensitive group health advisories
│   │
│   └── utils/
│       ├── metrics.py                 # MAE, RMSE, MAPE, sMAPE, R2 & Classification metrics
│       ├── config.py                  # YAML/Pydantic configuration loader
│       └── logging_utils.py           # Structured logging utility
│
├── models/
│   ├── arima/                         # Saved ARIMA model binaries
│   ├── xgboost/                       # Saved XGBoost booster models & feature schemas
│   ├── lstm/                          # Saved Causal LSTM weights & scaler checkpoints
│   ├── tft/                           # Saved TFT checkpoints
│   └── ensemble/                      # Saved Ridge stacking meta-learners per horizon
│
├── results/
│   ├── metrics/                       # Benchmark CSVs/JSONs per model and horizon
│   ├── predictions/                   # Out-of-fold and test predictions per model
│   ├── plots/                         # Evaluation curves, residuals, forecast plots
│   └── explanations/                  # SHAP summary plots, LIME explanation outputs
│
├── api/
│   ├── main.py                        # FastAPI application entrypoint
│   ├── routes/
│   │   ├── forecast.py                # Multi-horizon forecast endpoints
│   │   ├── explain.py                 # SHAP/LIME explanation endpoints
│   │   ├── anomaly.py                 # Anomaly detection & classification endpoints
│   │   └── health.py                  # CPCB category & public advisory endpoints
│   ├── schemas/
│   │   └── request_response.py        # Pydantic validation schemas
│   └── services/
│       └── model_service.py           # Model loader & inference manager
│
├── dashboard/
│   ├── app.py                         # Streamlit multi-page application
│   └── components/
│       ├── header.py                  # Station info and current status
│       ├── forecast_view.py           # Multi-horizon forecast with uncertainty bounds
│       ├── model_comparison.py        # Horizon benchmark metrics & comparisons
│       ├── explainability_view.py     # SHAP summary plots & LIME drill-downs
│       ├── anomaly_view.py            # Anomaly timeline & multi-signal classification
│       └── health_advisory.py         # CPCB gauge & public health guidance cards
│
├── tests/
│   ├── test_cpcb_aqi.py               # Unit tests against official CPCB reference breakpoints
│   ├── test_data_ingestion.py         # Data loading and station selector tests
│   ├── test_preprocessing.py          # Missing value handling & spike preservation
│   ├── test_feature_engineering.py    # Non-leakage lag, rolling, cyclical feature tests
│   ├── test_models.py                 # Causal LSTM, XGBoost, ARIMA, TFT shapes & inference
│   ├── test_ensemble.py               # Out-of-fold Ridge stacking leakage prevention
│   ├── test_anomaly.py                # Isolation Forest & 3-tier anomaly classifier tests
│   └── test_api.py                    # FastAPI endpoint integration tests
│
├── configs/
│   └── config.yaml                    # Central configuration file
│
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── PROJECT_PLAN.md
```

---

## 8. 22-Phase Implementation Roadmap

1. **Phase 1: Project Structure and Environment Setup**: Initialize workspace hierarchy, `.gitignore`, `.env.example`, `requirements.txt`, and `configs/config.yaml`.
2. **Phase 2: Real CAAQMS Station Audit and Data Ingestion**: Profile candidate Bengaluru stations across coverage, missingness, and pollutant completeness (including NH3 and Pb if available) via `src/data/station_selector.py`. Select the highest-quality station and ingest raw data into `data/raw/` (`notebooks/01_data_collection.ipynb`).
3. **Phase 3: Data Understanding and Physical Integrity Validation**: Audit timestamps, hourly sampling regularity, physical limits ($PM_{2.5} \ge 0, RH \in [0, 100]$), and missingness patterns (`src/data/validation.py`, `notebooks/02_data_understanding.ipynb`).
4. **Phase 4: Preprocessing and Spike-Preserving Imputation**: Construct regular hourly DateTimeIndex, apply bounded interpolation for short gaps, and preserve genuine pollution spikes (`src/data/preprocessing.py`, `notebooks/03_data_preprocessing.ipynb`).
5. **Phase 5: Official CPCB AQI Calculation & Operational Target Formulation**: Implement exact piecewise linear CPCB sub-index calculator and construct continuous hourly operational AQI target (`src/health/aqi_calculator.py`, `tests/test_cpcb_aqi.py`).
6. **Phase 6: Exploratory Data Analysis (EDA)**: Diurnal cycles, seasonal distributions, pollutant cross-correlations, ADF/KPSS stationarity tests (`notebooks/02_data_understanding.ipynb`, `notebooks/03_data_preprocessing.ipynb`).
7. **Phase 7: Feature Engineering with Strict Temporal Non-Leakage**: Construct multi-step lags ($t-1 \dots t-72$), backward-looking rolling statistics (6h, 12h, 24h, 72h), cyclical time encodings, and meteorological interaction features with zero future leakage ($t' \le t$) (`src/features/feature_engineering.py`, `notebooks/04_feature_engineering.ipynb`).
8. **Phase 8: Chronological Train / Validation / Test Split**: 70% Train, 15% Validation, 15% Out-of-Sample Test splits. Fit scalers strictly on the training partition. No random splits, no SMOTE on time-series regression.
9. **Phase 9: Naive Baseline and ARIMA Modeling**: Persistence and seasonal persistence baselines (`src/models/naive.py`) and validation-guided ARIMA / SARIMAX multi-step modeling for AQI (`src/models/arima.py`, `notebooks/05_arima.ipynb`).
10. **Phase 10: XGBoost Multi-Horizon Direct Modeling**: Multi-step direct regressors for AQI with validation-guided hyperparameter tuning (`src/models/xgboost_model.py`, `notebooks/06_xgboost.ipynb`).
11. **Phase 11: Causal Multi-Layer LSTM with MC Dropout**: Unidirectional causal LSTM network with sequence generator and Monte Carlo Dropout for epistemic uncertainty estimation on AQI (`src/models/lstm.py`, `notebooks/07_lstm.ipynb`).
12. **Phase 12: Temporal Fusion Transformer (TFT)**: Multi-horizon transformer with Variable Selection Networks, Gated Residual Networks, and quantile loss outputs on AQI (`src/models/tft.py`, `notebooks/08_tft.ipynb`).
13. **Phase 13: Individual Model Evaluation Across 8 Horizons**: Benchmark Naive, ARIMA, XGBoost, LSTM, and TFT across 1h, 3h, 6h, 12h, 24h, 48h, 72h, 168h on MAE, RMSE, MAPE, sMAPE, and $R^2$ using real experimental runs on AQI forecasting (`src/utils/metrics.py`).
14. **Phase 14: Leakage-Safe Ridge Stacking Meta-Learner**: Train Ridge regression on strictly out-of-fold validation predictions from base models, evaluate on untouched chronological test split for AQI (`src/models/ensemble.py`, `notebooks/09_ensemble.ipynb`).
15. **Phase 15: Uncertainty Estimation**: Quantify prediction intervals combining MC Dropout predictive distributions, TFT quantiles, and ensemble residual variance on AQI forecasts.
16. **Phase 16: Explainable AI (SHAP & LIME)**: SHAP TreeExplainer for XGBoost global/summary attribution and LIME for local event breakdowns, focused primarily on AQI forecasting drivers (`src/explainability/`, `notebooks/10_xai.ipynb`).
17. **Phase 17: Primary Anomaly Detection & Multi-Signal Categorization**: Isolation Forest operating on observed pollutant/AQI measurements, paired with secondary multi-signal contextual classifier outputting `likely sensor/data-quality anomaly`, `likely atmospheric pollution event`, or `uncertain anomaly` (`src/anomaly/`, `notebooks/11_anomaly_detection.ipynb`).
18. **Phase 18: Health Risk Classification & Public Advisories**: Map predicted AQI to 6-tier CPCB categories, evaluate classification metrics (Accuracy, Macro F1, Precision, Recall, Confusion Matrix), and generate general public health advisories (`src/health/`, `notebooks/12_final_evaluation.ipynb`).
19. **Phase 19: FastAPI REST API Development**: Modular endpoints for multi-horizon AQI forecast, SHAP/LIME explanations, anomaly categorization, and health risk advisories (`api/`).
20. **Phase 20: Streamlit Interactive Dashboard**: Multi-page interactive UI for AQI forecasts, comparisons, XAI, anomalies, and health guidance (`dashboard/`).
21. **Phase 21: Comprehensive Testing Suite**: Unit and integration tests covering CPCB calculation correctness, non-leakage feature generation, model shapes, Ridge stacking, anomaly categorization, and API routes (`tests/`).
22. **Phase 22: Documentation & Packaging**: Complete `README.md` and research synthesis (`results/metrics/benchmark_results.csv`).

---

## 9. Verification & Experimental Protocol

### 9.1 Automated Unit & Integration Tests
- `pytest tests/test_cpcb_aqi.py`: Verify sub-index calculation against official CPCB reference breakpoints.
- `pytest tests/test_feature_engineering.py`: Assert that all features for target $y_{t+h}$ depend strictly on $t' \le t$ with zero future leakage.
- `pytest tests/test_models.py`: Assert output dimensions, causality in LSTM (unidirectional forward pass), and inference consistency across horizons on AQI.
- `pytest tests/test_ensemble.py`: Verify out-of-fold split isolation and Ridge stacking weights.
- `pytest tests/test_anomaly.py`: Validate Isolation Forest on observed data and 3-tier classification logic.
- `pytest tests/test_api.py`: Verify FastAPI response schemas and HTTP status codes using `TestClient`.

### 9.2 Experimental Integrity
- Real data only from verified Bengaluru CAAQMS monitoring records.
- Zero fake metrics or synthetic research data.
- All benchmark tables populated exclusively from real experimental evaluation runs across all 8 horizons.
