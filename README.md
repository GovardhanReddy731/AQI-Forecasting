# An Explainable Ensemble AI Framework for Air Quality Index Forecasting with Health Risk Classification and Anomaly Detection

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B.svg)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end, reproducible research and production framework for multi-horizon **Air Quality Index (AQI)** forecasting, unsupervised anomaly detection, post-hoc model interpretability (SHAP & LIME), and automated public health risk governance based on continuous ambient air quality monitoring station (CAAQMS) measurements in Bengaluru, India.

---

## 🏛️ System Architecture

```mermaid
graph TD
    A[Real Bengaluru CAAQMS Station Data] --> B[Station Selection Audit & Ingestion]
    B --> C[Integrity Validation & Physical Sanity Checks]
    C --> D[Preprocessing & Spike-Preserving Gap Imputation]
    D --> E1[Official CPCB AQI Calculation & Verification]
    D --> E2[Operational Hourly AQI Target Formulation]
    E2 --> F[Feature Engineering: Lags, Rolling, Cyclical, Weather - Strictly t' <= t]
    F --> G[Chronological Train / Validation / Test Split]
    G --> H1[Naive Persistence Baseline]
    G --> H2[ARIMA / SARIMA Validation-Guided]
    G --> H3[XGBoost Direct Multi-Horizon]
    G --> H4[Causal Multi-Layer LSTM + MC Dropout]
    G --> H5[Temporal Fusion Transformer TFT]
    H1 & H2 & H3 & H4 & H5 --> I[Individual Model Evaluation: MAE, RMSE, MAPE, sMAPE, R2]
    I --> J[Leakage-Safe Out-Of-Fold / Val Predictions]
    J --> K[Ridge Regression Stacking Meta-Learner]
    K --> L[Final Ensemble Multi-Horizon AQI Forecast]
    L --> M[Uncertainty Estimation: MC Dropout & Prediction Intervals]
    L --> N[XAI: SHAP Global/Summary + LIME Local AQI Drivers]
    D --> O[Primary Anomaly Detection: Isolation Forest + Multi-Signal Categorization]
    L --> P[Derived CPCB Health Risk Classification & Generalized Public Advisories]
    M & N & O & P --> Q[FastAPI REST API Service]
    M & N & O & P --> R[Streamlit Interactive Dashboard]
```

---

## 🔬 Key Methodological Principles

### 1. Primary Forecasting Target vs. Ground Truth
- **Primary Predictand**: Direct forecasting of the **Operational Hourly AQI Target** across 8 horizons: **1h, 3h, 6h, 12h, 24h, 48h, 72h, and 168h (7 days)**.
- **Predictor Features**: Criteria pollutants ($\text{PM}_{2.5}, \text{PM}_{10}, \text{NO}_2, \text{SO}_2, \text{CO}, \text{O}_3, \text{NH}_3, [\text{Pb}]$) and meteorology ($\text{Temperature}, \text{Relative Humidity}, \text{Wind Speed}, \text{Wind Direction}$).
- **Official CPCB AQI**: Computed strictly using 24h (PM2.5, PM10, NO2, SO2, NH3, Pb) and 8h (CO, O3) rolling averages on official CPCB piecewise-linear breakpoints:
  $$I_p = I_{low} + \frac{I_{high} - I_{low}}{B_{high} - B_{low}} \cdot (C_p - B_{low})$$
  $$AQI_{\text{official}} = \max(I_1, I_2, \dots, I_p) \quad \text{subject to } \ge 3 \text{ pollutants with } \ge 1 \text{ PM}$$

### 2. Strict Temporal Non-Leakage Invariant
For any sample at time $t$ predicting horizon $t+h$:
$$X_t = \phi(\{ \text{AQI}_{t'}, \text{Pollutants}_{t'}, \text{Weather}_{t'} \}_{t' \le t})$$
- All rolling statistics use strictly backward-looking windows (`center=False`).
- Normalization scalers are fitted exclusively on the chronological training partition.

### 3. Forecasting Model Suite
- **Naive Baseline**: Persistence ($y_{t+h} = y_t$) and 24h diurnal seasonal persistence ($y_{t+h} = y_{t+h-24}$).
- **ARIMA / SARIMA**: Classical statistical autoregression with validation-guided order search.
- **XGBoost**: Direct multi-horizon gradient boosted regression trees.
- **Causal Multi-Layer LSTM**: Unidirectional recurrent architecture preserving temporal causality with **Monte Carlo Dropout** ($T=100$) for epistemic uncertainty estimation.
- **Temporal Fusion Transformer (TFT)**: Multi-horizon attention architecture with Variable Selection Networks and quantile loss ($P_{10}, P_{50}, P_{90}$).
- **Ridge Stacking Meta-Learner**: $L_2$-regularized linear blending trained strictly on out-of-fold validation predictions.

### 4. Primary Anomaly Detection & 3-Tier Taxonomy
Isolation Forest operates on observed multi-pollutant vectors, and a secondary contextual engine categorizes outliers into:
1. `likely sensor/data-quality anomaly`: Single-step jumps ($>200\mu g/m^3$), stuck flatlines ($6+$ hours), or $\text{PM}_{2.5} > \text{PM}_{10}$ contradictions.
2. `likely atmospheric pollution event`: Multi-pollutant combustion co-elevation ($\text{NO}_2, \text{CO}, \text{PM}$) under atmospheric stagnation ($\text{WS} < 1.5 m/s$).
3. `uncertain anomaly`: Ambiguous meteorological or borderline statistical cases.

### 5. Standardized Evaluation Suite
- **Continuous AQI Regression**: **MAE, RMSE, MAPE, sMAPE, and $R^2$** evaluated per model and horizon.
- **Derived Health-Risk Classification**: **Accuracy, Macro F1, Macro Precision, Macro Recall, and Confusion Matrix** across the 6 CPCB categories (Good to Severe).

---

## 📁 Repository Structure

```
AQI-Forecasting/
│
├── data/
│   ├── raw/                  # Unmodified raw CAAQMS station datasets
│   ├── interim/              # Cleaned, validated time-series before feature engineering
│   ├── processed/            # Final feature-engineered matrices and splits
│   └── external/             # CPCB breakpoint tables & station metadata
│
├── notebooks/
│   ├── 01_data_collection.ipynb       # Station audit, ranking & ingestion
│   ├── 02_data_understanding.ipynb    # Data profile, physical sanity & missingness
│   ├── 03_data_preprocessing.ipynb    # Missing imputation, alignment, spike preservation
│   ├── 04_feature_engineering.ipynb   # Lags, rolling, cyclical & weather features (t' <= t)
│   ├── 05_arima.ipynb                 # Stationarity (ADF), ACF/PACF, validation-guided ARIMA
│   ├── 06_xgboost.ipynb               # XGBoost tuning & multi-horizon direct AQI modeling
│   ├── 07_lstm.ipynb                  # Causal LSTM & MC Dropout modeling
│   ├── 08_tft.ipynb                   # Temporal Fusion Transformer modeling
│   ├── 09_ensemble.ipynb              # Leak-free out-of-fold Ridge stacking
│   ├── 10_xai.ipynb                   # TreeExplainer, Deep/Kernel SHAP, LIME on AQI
│   ├── 11_anomaly_detection.ipynb     # Isolation Forest & 3-tier anomaly classifier
│   └── 12_final_evaluation.ipynb      # Multi-horizon comparison & benchmark synthesis
│
├── src/
│   ├── data/                 # Ingestion, station selector, validation, preprocessing
│   ├── features/             # Non-leaking lags, rolling stats, cyclical, weather
│   ├── models/               # Naive, ARIMA, XGBoost, Causal LSTM, TFT, Ridge Stacking
│   ├── explainability/       # SHAP TreeExplainer & LIME local rules
│   ├── anomaly/              # Isolation Forest & 3-tier contextual classifier
│   ├── health/               # CPCB AQI formulas, risk classifier & public advisories
│   └── utils/                # Metrics (MAE/RMSE/sMAPE/F1), config loader, logger
│
├── models/                   # Saved model binaries, checkpoints & scalers
├── results/                  # Evaluation metrics CSVs, prediction arrays, plots, XAI dumps
├── api/                      # Production FastAPI REST backend (routes, schemas, services)
├── dashboard/                # Interactive Streamlit UI & Plotly visualizers
├── tests/                    # Unit and integration test suite
├── configs/config.yaml       # Central configuration parameters
├── requirements.txt          # Python dependencies
├── PROJECT_PLAN.md           # Research specifications & roadmap
└── README.md
```

---

## 🚀 Quickstart & Installation

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/your-username/AQI-Forecasting.git
cd AQI-Forecasting

python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Test Suite
```bash
pytest tests/ -v
```

### 3. Launch FastAPI REST Backend
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```
- Swagger API Docs: `http://localhost:8000/docs`
- Redoc API Docs: `http://localhost:8000/redoc`

### 4. Launch Streamlit Interactive Dashboard
```bash
streamlit run dashboard/app.py
```
- Access the web interface at `http://localhost:8501`.

---

## 📡 API Endpoints Overview

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health status check |
| `POST` | `/api/v1/forecast` | Returns multi-horizon AQI forecast (1h to 168h) with uncertainty intervals |
| `POST` | `/api/v1/explain` | Returns SHAP and LIME feature attributions explaining forecast drivers |
| `POST` | `/api/v1/anomaly/detect` | Runs Isolation Forest detection and 3-tier contextual classification |
| `GET` | `/api/v1/health/risk` | Returns CPCB category and general public health guidance |
| `GET` | `/api/v1/health/categories` | Lists all 6 CPCB categories, breakpoints, and color encodings |

---

## 📄 License & Disclaimer

- **License**: MIT License.
- **Health Guidance Disclaimer**: Public health advisories generated by this framework constitute general public-health guidance based on official CPCB standards and do **not** constitute personalized medical advice.
