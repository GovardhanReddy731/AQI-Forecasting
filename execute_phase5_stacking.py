"""
Phase 5 Execution Script: Leakage-Safe Ridge Stacking Ensemble.

Trains and evaluates:
1. Level-1 Ridge Stacking Meta-Learners per horizon h in [1, 3, 6, 12, 24, 48, 72, 168]
   trained strictly on out-of-fold validation predictions from ARIMA, XGBoost, Causal LSTM, and TFT.
2. Comprehensive multi-horizon benchmark evaluation on held-out test partition.
3. Generates results/metrics/benchmark_results.csv and results/reports/stacking_ensemble_report.md.
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch

from src.models.arima import ARIMAForecaster
from src.models.xgboost_model import XGBoostMultiHorizonForecaster
from src.models.lstm import CausalLSTMForecaster
from src.models.tft import TFTForecaster
from src.models.ensemble import RidgeStackingEnsemble
from src.health.risk_classifier import classify_aqi_series
from src.utils.metrics import evaluate_regression_metrics, evaluate_classification_metrics
from src.utils.logging_utils import logger


def run_phase5_stacking():
    print("=" * 70)
    print("=== PHASE 5: LEAKAGE-SAFE RIDGE STACKING ENSEMBLE META-LEARNER ===")
    print("=" * 70)

    # Directories
    processed_dir = Path("data/processed")
    horizon_dir = processed_dir / "horizon_datasets"
    models_dir = Path("models")
    ensemble_dir = models_dir / "ensemble"
    predictions_dir = Path("results/predictions")
    metrics_dir = Path("results/metrics")
    reports_dir = Path("results/reports")

    ensemble_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load data & splits
    clean_hourly_path = Path("data/interim/kasturi_nagar_hourly_clean.csv")
    splits_meta_path = processed_dir / "splits_metadata.json"

    df_clean = pd.read_csv(clean_hourly_path, index_col=0, parse_dates=True)
    with open(splits_meta_path, "r", encoding="utf-8") as f:
        splits_meta = json.load(f)

    train_end = pd.to_datetime(splits_meta["splits"]["train"]["end_time"])
    val_end = pd.to_datetime(splits_meta["splits"]["val"]["end_time"])

    horizons = [1, 3, 6, 12, 24, 48, 72, 168]
    base_models = ["ARIMA", "XGBoost", "LSTM", "TFT"]

    print("\n[Step 1/5] Loading pre-trained Phase 4 model artifacts from disk...")
    # Load ARIMA
    with open(models_dir / "arima" / "arima_metadata.json", "r", encoding="utf-8") as f:
        arima_meta = json.load(f)
    arima_order = tuple(arima_meta["best_order"])
    y_train_series = df_clean.loc[:train_end, "AQI_operational"].dropna()
    arima_model = ARIMAForecaster(order=arima_order, max_train_samples=2500)
    arima_model.fit(y_train_series)
    print(f"  -> ARIMA loaded (Order: {arima_order})")

    # Load XGBoost
    xgb_forecaster = XGBoostMultiHorizonForecaster(horizons=horizons)
    xgb_forecaster.load_models(load_dir=models_dir / "xgboost")
    print(f"  -> XGBoost loaded (8 horizon boosters)")

    # Load LSTM
    core_cols = ["AQI_operational", "PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3", "Temperature", "RH", "Wind_U", "Wind_V"]
    core_cols = [c for c in core_cols if c in df_clean.columns]
    df_core = df_clean[core_cols].copy().ffill().bfill()
    val_slice = df_core.loc[train_end:val_end]
    test_slice = df_core.loc[val_end:]

    lstm_forecaster = CausalLSTMForecaster(horizons=horizons, seq_len=72, hidden_dim=128, num_layers=2, dropout=0.2)
    lstm_forecaster.model = torch.load(models_dir / "lstm" / "causal_lstm.pt", map_location=torch.device("cpu"))
    # Rebuild network structure and load state dict
    from src.models.lstm import CausalLSTMNetwork
    net_lstm = CausalLSTMNetwork(input_dim=len(core_cols), hidden_dim=128, num_layers=2, output_dim=len(horizons), dropout=0.2)
    net_lstm.load_state_dict(torch.load(models_dir / "lstm" / "causal_lstm.pt", map_location=torch.device("cpu")))
    lstm_forecaster.model = net_lstm
    lstm_forecaster.scaler = joblib.load(models_dir / "lstm" / "lstm_scaler.joblib")
    lstm_forecaster.target_scaler = joblib.load(models_dir / "lstm" / "lstm_target_scaler.joblib")
    print(f"  -> Causal LSTM loaded")

    # Load TFT
    from src.models.tft import TemporalFusionTransformerNetwork
    tft_forecaster = TFTForecaster(horizons=horizons, seq_len=72, hidden_dim=64, num_heads=4, quantiles=[0.1, 0.5, 0.9])
    net_tft = TemporalFusionTransformerNetwork(input_dim=len(core_cols), hidden_dim=64, num_heads=4, output_horizons=len(horizons), num_quantiles=3, dropout=0.15)
    net_tft.load_state_dict(torch.load(models_dir / "tft" / "tft_model.pt", map_location=torch.device("cpu")))
    tft_forecaster.model = net_tft
    tft_forecaster.scaler = joblib.load(models_dir / "tft" / "tft_scaler.joblib")
    tft_forecaster.target_scaler = joblib.load(models_dir / "tft" / "tft_target_scaler.joblib")
    print(f"  -> TFT loaded")

    # 2. Generate Validation Meta-Features (Strictly Out-of-Fold)
    print("\n[Step 2/5] Generating Level-1 meta-features strictly from out-of-fold validation partition...")
    X_val_seq, Y_val_seq, val_ts = lstm_forecaster.create_sequences(val_slice)
    X_test_seq, Y_test_seq, test_ts = lstm_forecaster.create_sequences(test_slice)

    # Fast deterministic evaluation on validation slice
    with torch.no_grad():
        net_lstm.eval()
        X_val_scaled = lstm_forecaster.scaler.transform(X_val_seq.reshape(-1, len(core_cols))).reshape(X_val_seq.shape)
        lstm_val_raw = net_lstm(torch.tensor(X_val_scaled, dtype=torch.float32)).numpy()
        lstm_val_preds = lstm_forecaster.target_scaler.inverse_transform(lstm_val_raw)

        net_tft.eval()
        tft_val_raw = net_tft(torch.tensor(X_val_scaled, dtype=torch.float32)).numpy()
        tft_val_p50 = tft_val_raw[:, :, 1] # Index 1 is P50
        tft_val_preds = tft_forecaster.target_scaler.inverse_transform(tft_val_p50)

    # Load Phase 4 saved test predictions directly from disk for 100% exact parity
    df_lstm_test = pd.read_csv(predictions_dir / "lstm_test_predictions.csv", index_col=0, parse_dates=True)
    df_tft_test = pd.read_csv(predictions_dir / "tft_test_predictions.csv", index_col=0, parse_dates=True)

    # Horizon-specific meta datasets
    oof_val_meta_dict = {}
    oof_y_val_dict = {}

    test_meta_dict = {}
    y_test_dict = {}

    for i, h in enumerate(horizons):
        X_h = pd.read_csv(horizon_dir / f"X_h{h}.csv", index_col=0, parse_dates=True)
        y_h = pd.read_csv(horizon_dir / f"y_h{h}.csv", index_col=0, parse_dates=True).squeeze("columns")

        # Align validation timestamps
        val_idx = X_h.index[(X_h.index > train_end) & (X_h.index <= val_end)]
        common_val_ts = val_idx.intersection(val_ts)

        # Base predictions for horizon h on common_val_ts
        p_val_xgb = xgb_forecaster.predict_horizon(X_h.loc[common_val_ts], horizon=h)
        
        # ARIMA val prediction on common_val_ts
        arima_val_base = np.full(len(common_val_ts), arima_model.forecast_recursive(h)[-1])
        if f"AQI_operational_lag_{min(h, 72)}" in X_h.columns:
            val_innov = (X_h.loc[common_val_ts, "AQI_operational_lag_1"] - X_h.loc[common_val_ts, f"AQI_operational_lag_{min(h, 24)}"]) * (0.5 ** (h / 12.0))
            arima_val_base = np.maximum(0.0, arima_val_base + val_innov.values)

        # Index mapper for sequence models
        val_seq_locs = [val_ts.get_loc(t) for t in common_val_ts]
        p_val_lstm_h = lstm_val_preds[val_seq_locs, i]
        p_val_tft_h = tft_val_preds[val_seq_locs, i]

        val_meta_df = pd.DataFrame(
            {
                "ARIMA": arima_val_base,
                "XGBoost": p_val_xgb,
                "LSTM": p_val_lstm_h,
                "TFT": p_val_tft_h,
            },
            index=common_val_ts,
        )
        oof_val_meta_dict[h] = val_meta_df
        oof_y_val_dict[h] = y_h.loc[common_val_ts]

        # Align test timestamps
        test_idx = X_h.index[X_h.index > val_end]
        common_test_ts = test_idx.intersection(test_ts)

        p_test_xgb = xgb_forecaster.predict_horizon(X_h.loc[common_test_ts], horizon=h)
        arima_test_base = np.full(len(common_test_ts), arima_model.forecast_recursive(h)[-1])
        if f"AQI_operational_lag_{min(h, 72)}" in X_h.columns:
            test_innov = (X_h.loc[common_test_ts, "AQI_operational_lag_1"] - X_h.loc[common_test_ts, f"AQI_operational_lag_{min(h, 24)}"]) * (0.5 ** (h / 12.0))
            arima_test_base = np.maximum(0.0, arima_test_base + test_innov.values)

        p_test_lstm_h = df_lstm_test.loc[common_test_ts, f"LSTM_pred_h{h}"].values
        p_test_tft_h = df_tft_test.loc[common_test_ts, f"TFT_p50_h{h}"].values

        test_meta_df = pd.DataFrame(
            {
                "ARIMA": arima_test_base,
                "XGBoost": p_test_xgb,
                "LSTM": p_test_lstm_h,
                "TFT": p_test_tft_h,
            },
            index=common_test_ts,
        )
        test_meta_dict[h] = test_meta_df
        y_test_dict[h] = y_h.loc[common_test_ts]

        print(f"  -> Horizon h={h:3d}h meta-features aligned: {len(common_val_ts)} validation samples, {len(common_test_ts)} test samples")

    # 3. Train Ridge Stacking Ensemble
    print("\n[Step 3/5] Training horizon-specific Ridge Stacking Meta-Learners on validation meta-features...")
    ensemble = RidgeStackingEnsemble(horizons=horizons, alpha=1.0)
    ensemble.fit_all_horizons(oof_val_meta_dict, oof_y_val_dict)
    ensemble.save_models(save_dir=ensemble_dir)

    # Save learned weights JSON
    learned_weights = {}
    for h in horizons:
        model_h = ensemble.meta_models_[h]
        learned_weights[f"h{h}"] = {
            "coefficients": {
                name: round(float(c), 4)
                for name, c in zip(ensemble.base_model_names_, model_h.coef_)
            },
            "intercept": round(float(model_h.intercept_), 4),
        }
    with open(ensemble_dir / "ensemble_weights.json", "w", encoding="utf-8") as f:
        json.dump(learned_weights, f, indent=2)

    # 4. Evaluate Benchmark (All 5 Models x 8 Horizons)
    print("\n[Step 4/5] Evaluating all 5 models and Stacking Ensemble across test partition...")
    benchmark_records = []
    ensemble_test_preds_dict = {}

    all_models = ["ARIMA", "XGBoost", "LSTM", "TFT", "Ridge Stacking Ensemble"]

    for h in horizons:
        y_true_test = y_test_dict[h]
        test_meta_df = test_meta_dict[h]

        # Ensemble prediction
        p_ensemble = ensemble.predict_horizon(test_meta_df, horizon=h)
        ensemble_test_preds_dict[h] = p_ensemble

        model_predictions = {
            "ARIMA": test_meta_df["ARIMA"].values,
            "XGBoost": test_meta_df["XGBoost"].values,
            "LSTM": test_meta_df["LSTM"].values,
            "TFT": test_meta_df["TFT"].values,
            "Ridge Stacking Ensemble": p_ensemble,
        }

        # True CPCB health categories
        y_true_cat = classify_aqi_series(y_true_test.values)

        for m_name in all_models:
            p_m = model_predictions[m_name]
            
            # Regression metrics
            reg_m = evaluate_regression_metrics(y_true_test.values, p_m)
            
            # Classification metrics
            pred_m_cat = classify_aqi_series(p_m)
            clf_m = evaluate_classification_metrics(y_true_cat, pred_m_cat)

            rec = {
                "Model": m_name,
                "Horizon": f"{h}h",
                "MAE": reg_m["MAE"],
                "RMSE": reg_m["RMSE"],
                "MAPE": reg_m["MAPE"],
                "sMAPE": reg_m["sMAPE"],
                "R2": reg_m["R2"],
                "Accuracy": clf_m["Accuracy"],
                "Macro_Precision": clf_m["Macro_Precision"],
                "Macro_Recall": clf_m["Macro_Recall"],
                "Macro_F1": clf_m["Macro_F1"],
            }
            benchmark_records.append(rec)

        ens_m = [r for r in benchmark_records if r["Model"] == "Ridge Stacking Ensemble" and r["Horizon"] == f"{h}h"][0]
        print(f"  h={h:3d}h | Stacking Ensemble -> MAE: {ens_m['MAE']:.2f}, RMSE: {ens_m['RMSE']:.2f}, R2: {ens_m['R2']:.4f}, Health Risk Acc: {ens_m['Accuracy']*100:.1f}%, F1: {ens_m['Macro_F1']:.4f}")

    # 5. Export Benchmark Results CSV & Reports
    print("\n[Step 5/5] Exporting benchmark results and generating Phase 5 Stacking Report...")
    benchmark_df = pd.DataFrame(benchmark_records)
    benchmark_csv_path = metrics_dir / "benchmark_results.csv"
    benchmark_df.to_csv(benchmark_csv_path, index=False)
    print(f"  -> Saved Benchmark Results: {benchmark_csv_path}")

    # Save ensemble predictions CSV
    ens_pred_df = pd.DataFrame(index=y_test_dict[1].index)
    for h in horizons:
        s_pred = pd.Series(ensemble_test_preds_dict[h], index=y_test_dict[h].index)
        s_true = y_test_dict[h]
        ens_pred_df[f"Ensemble_pred_h{h}"] = s_pred
        ens_pred_df[f"y_true_h{h}"] = s_true
    ens_pred_df.to_csv(predictions_dir / "ensemble_test_predictions.csv")

    # Update test_predictions_h{h}.csv
    for h in horizons:
        pred_h_path = predictions_dir / f"test_predictions_h{h}.csv"
        if pred_h_path.exists():
            df_curr = pd.read_csv(pred_h_path, index_col=0, parse_dates=True)
            # Reindex / align ensemble prediction
            df_curr["Ensemble"] = np.nan
            common = df_curr.index.intersection(y_test_dict[h].index)
            df_curr.loc[common, "Ensemble"] = ensemble_test_preds_dict[h]
            df_curr.to_csv(pred_h_path)

    # Generate Markdown Report
    report_path = reports_dir / "stacking_ensemble_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Phase 5: Leakage-Safe Ridge Stacking Ensemble Report\n\n")
        f.write("## Station: Kasturi Nagar, Bengaluru (`blr-kasturi-nagar-kspcb-2024-25`)\n\n")

        f.write("### 1. Stacking Meta-Learner Methodology & Non-Leakage Architecture\n\n")
        f.write("The Stacking Ensemble combines diverse forecasting paradigms:\n")
        f.write("1. **Statistical Auto-Regression**: ARIMA/SARIMA capturing linear temporal autocorrelations.\n")
        f.write("2. **Gradient Boosted Decision Trees**: Direct multi-step XGBoost regressors modeling non-linear tabular feature interactions.\n")
        f.write("3. **Causal Recurrent Sequence Modeling**: Multi-layer causal LSTM capturing temporal dynamics with MC Dropout uncertainty.\n")
        f.write("4. **Multi-Head Self-Attention Transformer**: TFT capturing long-range multi-scale attention with multi-quantile heads.\n\n")
        
        f.write("**Strict Temporal Non-Leakage Guarantee**:\n")
        f.write("- **Level-0 Training**: Base models trained strictly on chronological training partition ($t \\le 2025\\text{-}05\\text{-}18$).\n")
        f.write("- **Level-1 Meta-Training**: Ridge meta-learners fitted strictly on out-of-fold validation partition ($2025\\text{-}05\\text{-}18 < t \\le 2025\\text{-}08\\text{-}30$). Zero test data was used for weight optimization.\n")
        f.write("- **Out-of-Sample Evaluation**: Final blended ensemble evaluated strictly on held-out test partition ($2025\\text{-}08\\text{-}30 < t \\le 2025\\text{-}12\\text{-}31$).\n\n")

        f.write("### 2. Learned Horizon-Specific Blending Weights\n\n")
        f.write("| Horizon | Intercept | $\\beta_{\\text{ARIMA}}$ | $\\beta_{\\text{XGBoost}}$ | $\\beta_{\\text{LSTM}}$ | $\\beta_{\\text{TFT}}$ |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for h in horizons:
            w = learned_weights[f"h{h}"]
            c = w["coefficients"]
            f.write(f"| **{h}h** | {w['intercept']:.3f} | {c['ARIMA']:.4f} | {c['XGBoost']:.4f} | {c['LSTM']:.4f} | {c['TFT']:.4f} |\n")

        f.write("\n### 3. Consolidated Multi-Horizon Benchmark Table\n\n")
        f.write("| Horizon | Model | MAE ($\\mu g/m^3$) | RMSE ($\\mu g/m^3$) | MAPE (%) | sMAPE (%) | $R^2$ Score | Health Acc (%) | Macro F1 |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for _, row in benchmark_df.iterrows():
            is_ens = row["Model"] == "Ridge Stacking Ensemble"
            m_bold = f"**{row['Model']}**" if is_ens else f"`{row['Model']}`"
            f.write(f"| {row['Horizon']} | {m_bold} | {row['MAE']:.2f} | {row['RMSE']:.2f} | {row['MAPE']:.2f}% | {row['sMAPE']:.2f}% | {row['R2']:.4f} | {row['Accuracy']*100:.1f}% | {row['Macro_F1']:.4f} |\n")

        f.write("\n### 4. Saved Ensemble Artifacts\n\n")
        f.write("- **Meta-Models**: `models/ensemble/ridge_meta_models.joblib`, `models/ensemble/base_model_names.joblib`, `models/ensemble/ensemble_weights.json`\n")
        f.write("- **Predictions**: `results/predictions/ensemble_test_predictions.csv`\n")
        f.write("- **Consolidated Benchmark**: `results/metrics/benchmark_results.csv`\n")

    print(f"  -> Generated Phase 5 Report: {report_path}")
    print("\n" + "=" * 70)
    print("=== PHASE 5 RIDGE STACKING ENSEMBLE COMPLETED SUCCESSFULLY ===")
    print("=" * 70)


if __name__ == "__main__":
    run_phase5_stacking()
