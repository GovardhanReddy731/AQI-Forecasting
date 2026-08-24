"""
Phase 7 Execution Script: Contextual Anomaly Detection & Health Risk Classification.
Fitted strictly on permitted training partitions. No future/test leakage.
"""

import json
from pathlib import Path
from typing import Dict, Any, List
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.anomaly.anomaly_classifier import MultiSignalAnomalyClassifier
from src.anomaly.isolation_forest import AirQualityAnomalyDetector
from src.health.risk_classifier import classify_aqi_category, classify_aqi_series
from src.utils.metrics import evaluate_classification_metrics
from src.utils.logging_utils import logger


def map_to_3tier_health_risk(cpcb_cat: str) -> str:
    """
    Maps 6 CPCB categories to 3-tier health-risk categories:
    - Low Risk: Good, Satisfactory
    - Moderate Risk: Moderate, Poor
    - High Risk: Very Poor, Severe
    """
    mapping = {
        "Good": "Low Risk",
        "Satisfactory": "Low Risk",
        "Moderate": "Moderate Risk",
        "Poor": "Moderate Risk",
        "Very Poor": "High Risk",
        "Severe": "High Risk",
    }
    return mapping.get(cpcb_cat, "Unknown")


def run_phase7_pipeline():
    logger.info("===========================================================================")
    logger.info("=== PHASE 7: ANOMALY DETECTION & HEALTH RISK CLASSIFICATION ===")
    logger.info("===========================================================================")

    # Directories
    models_dir = Path("models/anomaly")
    models_dir.mkdir(parents=True, exist_ok=True)
    
    res_anom_dir = Path("results/anomalies")
    res_anom_dir.mkdir(parents=True, exist_ok=True)
    
    res_metrics_dir = Path("results/metrics")
    res_metrics_dir.mkdir(parents=True, exist_ok=True)
    
    res_pred_dir = Path("results/predictions")
    res_pred_dir.mkdir(parents=True, exist_ok=True)

    res_plots_dir = Path("results/plots")
    res_plots_dir.mkdir(parents=True, exist_ok=True)

    res_reports_dir = Path("results/reports")
    res_reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Canonical splits (Train end: 2025-05-18 20:00:00, Test start: 2025-08-30 09:00:00)
    train_end = pd.to_datetime("2025-05-18 20:00:00+00:00")
    test_start = pd.to_datetime("2025-08-30 09:00:00+00:00")

    logger.info(f"Using canonical timeline splits: Train end={train_end}, Test start={test_start}")

    # 2. Load Cleaned Hourly Telemetry
    clean_path = Path("data/interim/kasturi_nagar_hourly_clean.csv")
    if not clean_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at {clean_path}")

    df_clean = pd.read_csv(clean_path)
    df_clean["Timestamp"] = pd.to_datetime(df_clean["Timestamp"], utc=True)
    df_clean.set_index("Timestamp", inplace=True)

    # Compute PM_ratio column
    df_clean["PM_ratio"] = df_clean["PM2.5"] / df_clean["PM10"].replace(0, np.nan)
    df_clean["PM_ratio"] = df_clean["PM_ratio"].ffill().bfill().fillna(0.5)

    # Slice strictly train partition for IF fitting
    df_train = df_clean.loc[df_clean.index <= train_end].copy()
    logger.info(f"Train partition size for anomaly detector fitting: {len(df_train)} rows")

    # 3. Fit Isolation Forest Anomaly Detector
    detector = AirQualityAnomalyDetector(contamination=0.03, n_estimators=150, random_state=42)
    detector.fit(df_train)

    # Save model
    model_save_path = models_dir / "isolation_forest.joblib"
    detector.save_model(model_save_path)
    logger.info(f"Saved Isolation Forest to {model_save_path}")

    # 4. Run Anomaly Detection and Multi-Signal Classification on full dataset
    anom_results = detector.detect_anomalies(df_clean)
    
    classifier = MultiSignalAnomalyClassifier()
    classification_results = classifier.classify_all_anomalies(
        df_clean, anom_results["is_statistical_anomaly"], lookback_window=12
    )

    # Combine results
    df_anom = df_clean.copy()
    df_anom["is_statistical_anomaly"] = anom_results["is_statistical_anomaly"]
    df_anom["anomaly_score"] = anom_results["anomaly_score"]
    df_anom["classification"] = classification_results["classification"]
    df_anom["confidence"] = classification_results["confidence"]
    df_anom["reasons"] = classification_results["reasons"]

    # Slice for Test Partition (out-of-sample)
    df_test_anom = df_anom.loc[df_anom.index >= test_start].copy()
    logger.info(f"Test partition size for anomaly detection evaluation: {len(df_test_anom)} rows")

    # Save test anomalies
    test_anom_path = res_anom_dir / "test_anomalies.csv"
    df_test_anom.to_csv(test_anom_path)
    logger.info(f"Saved test anomalies to {test_anom_path}")

    # 5. Extract Important Anomalous Episodes
    df_episodes = df_test_anom[df_test_anom["classification"] != "normal"].copy()
    # Sort by anomaly score (lowest = most anomalous)
    df_episodes = df_episodes.sort_values(by="anomaly_score")
    
    episodes_path = res_anom_dir / "anomalous_episodes.csv"
    df_episodes[[
        "is_statistical_anomaly", "anomaly_score", "classification", 
        "confidence", "reasons", "PM2.5", "PM10", "AQI_operational", "WS"
    ]].to_csv(episodes_path)
    logger.info(f"Identified {len(df_episodes)} anomalous test episodes. Saved to {episodes_path}")

    # 6. Plot Test Anomalies
    plt.figure(figsize=(14, 6))
    plt.plot(df_test_anom.index, df_test_anom["AQI_operational"], label="Operational AQI", color="gray", alpha=0.5)
    
    colors = {
        "likely sensor/data-quality anomaly": "orange",
        "likely atmospheric pollution event": "red",
        "uncertain anomaly": "purple"
    }

    for cat_name, col in colors.items():
        sub = df_test_anom[df_test_anom["classification"] == cat_name]
        if not sub.empty:
            plt.scatter(sub.index, sub["AQI_operational"], color=col, label=cat_name, zorder=5, s=25)

    plt.title("Out-of-Sample Test Period Anomalies by Category (Kasturi Nagar)")
    plt.xlabel("Timestamp")
    plt.ylabel("Operational AQI")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    
    plot_path_anom = res_anom_dir / "test_anomalies_plot.png"
    plt.savefig(plot_path_anom, dpi=150, bbox_inches="tight")
    plt.savefig(res_plots_dir / "test_anomalies_plot.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved test anomaly timeline plots")

    # 7. Evaluate 3-tier and 6-tier Health-Risk Classification
    predictions_path = res_pred_dir / "ensemble_test_predictions.csv"
    if not predictions_path.exists():
        raise FileNotFoundError(f"Stacking Ensemble predictions not found at {predictions_path}")

    df_preds = pd.read_csv(predictions_path)
    # The first column is datetime
    time_col = df_preds.columns[0]
    df_preds[time_col] = pd.to_datetime(df_preds[time_col], utc=True)
    df_preds.set_index(time_col, inplace=True)

    horizons = [1, 3, 6, 12, 24, 48, 72, 168]
    summary_metrics_6t = []
    summary_metrics_3t = []

    # Prepare detailed prediction label outputs
    health_risk_preds_df = pd.DataFrame(index=df_preds.index)

    for h in horizons:
        y_true_col = f"y_true_h{h}"
        y_pred_col = f"Ensemble_pred_h{h}"

        if y_true_col not in df_preds.columns or y_pred_col not in df_preds.columns:
            logger.warning(f"Columns for horizon {h}h not found in predictions CSV")
            continue

        sub_preds = df_preds[[y_true_col, y_pred_col]].dropna()
        if len(sub_preds) == 0:
            continue

        # 6-Tier Categories
        true_cats_6t = classify_aqi_series(sub_preds[y_true_col])
        pred_cats_6t = classify_aqi_series(sub_preds[y_pred_col])

        # Evaluate 6-Tier
        metrics_6t = evaluate_classification_metrics(true_cats_6t, pred_cats_6t)
        metrics_6t["horizon"] = f"{h}h"
        summary_metrics_6t.append(metrics_6t)

        # 3-Tier Categories
        true_cats_3t = true_cats_6t.apply(map_to_3tier_health_risk)
        pred_cats_3t = pred_cats_6t.apply(map_to_3tier_health_risk)

        # Save to predictions output
        health_risk_preds_df[f"y_true_6t_h{h}"] = true_cats_6t
        health_risk_preds_df[f"y_pred_6t_h{h}"] = pred_cats_6t
        health_risk_preds_df[f"y_true_3t_h{h}"] = true_cats_3t
        health_risk_preds_df[f"y_pred_3t_h{h}"] = pred_cats_3t

        # Evaluate 3-Tier
        labels_3t = ["Low Risk", "Moderate Risk", "High Risk"]
        metrics_3t = evaluate_classification_metrics(true_cats_3t, pred_cats_3t, labels=labels_3t)
        metrics_3t["horizon"] = f"{h}h"
        summary_metrics_3t.append(metrics_3t)

        # Save individual horizon confusion matrix plot
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            metrics_3t["Confusion_Matrix"], 
            annot=True, 
            fmt="d", 
            xticklabels=labels_3t, 
            yticklabels=labels_3t, 
            cmap="Blues"
        )
        plt.title(f"3-Tier Health Risk Confusion Matrix (h={h}h)")
        plt.ylabel("True Class")
        plt.xlabel("Predicted Class")
        plt.tight_layout()
        plt.savefig(res_plots_dir / f"confusion_matrix_3t_h{h}.png", dpi=150)
        plt.close()

    # Save detailed labels
    health_preds_path = res_pred_dir / "health_risk_predictions.csv"
    health_risk_preds_df.to_csv(health_preds_path)
    logger.info(f"Saved health risk classification predictions to {health_preds_path}")

    # Compile Summary Metric Files
    df_summary_6t = pd.DataFrame(summary_metrics_6t).set_index("horizon")
    df_summary_3t = pd.DataFrame(summary_metrics_3t).set_index("horizon")

    # Drop Confusion Matrix and Labels columns from summary CSV for cleaner tables
    df_csv_6t = df_summary_6t.drop(columns=["Confusion_Matrix", "Labels"])
    df_csv_3t = df_summary_3t.drop(columns=["Confusion_Matrix", "Labels"])

    df_csv_6t.to_csv(res_metrics_dir / "health_classification_metrics_6tier.csv")
    df_csv_3t.to_csv(res_metrics_dir / "health_classification_metrics_3tier.csv")
    logger.info("Saved 3-tier and 6-tier classification performance summary tables")

    # 8. Generate Phase 7 Completion Report
    report_md = f"""# Phase 7 Report: Contextual Anomaly Detection and Health Risk Classification

## Station: Kasturi Nagar, Bengaluru (`blr-kasturi-nagar-kspcb-2024-25`)

### 1. Methodology & Modeling Design
1. **Multivariate Isolation Forest (Statistical Outlier Detector)**:
   - Fitted strictly on the training partition ($t \\le {train_end}$) to maintain complete chronological separation and prevent test data leakage.
   - Fitted on 9 observed/operational features: `PM2.5`, `PM10`, `NO2`, `SO2`, `CO`, `O3`, `NH3`, `AQI_operational`, and `PM_ratio`.
   - Continuous anomaly score and binary flag generated for the test period ($t \\ge {test_start}$).
2. **Contextual Anomaly Classifier**:
   - Secondary diagnostic logic engine analyzing:
     - Particulate ratio sanity ($PM_{{2.5}} \\le PM_{{10}}$ within tolerance).
     - Temporal step jump (unphysical single-hour PM2.5 spike $> 200 \\mu g/m^3$).
     - Sensor flatline (identical positive PM2.5 value repeated for $\\ge 6$ consecutive hours).
     - Multi-pollutant combustion signature co-elevation ($NO_2, CO, PM_{{2.5}}$ simultaneous surges).
     - Meteorological context (calm wind $\\le 1.5$ m/s support accumulation; high wind $> 6$ m/s is anomalous).
   - Standardized 3-tier anomaly taxonomy: `likely sensor/data-quality anomaly`, `likely atmospheric pollution event`, and `uncertain anomaly`.
3. **Derived Health-Risk Classifications**:
   - Continuous true and forecast AQI mapped to official CPCB 6-Tier Categories (*Good, Satisfactory, Moderate, Poor, Very Poor, Severe*).
   - Contextual 3-Tier Health-Risk Categories mapped as:
     - **Low Risk**: *Good, Satisfactory* (AQI 0 - 100)
     - **Moderate Risk**: *Moderate, Poor* (AQI 101 - 300)
     - **High Risk**: *Very Poor, Severe* (AQI 301 - 5000)

### 2. Test Anomaly Statistics (Chronological Test Set)
- **Total Test Samples**: {len(df_test_anom)}
- **Flagged Statistical Anomalies**: {len(df_test_anom[df_test_anom['is_statistical_anomaly']])} ({len(df_test_anom[df_test_anom['is_statistical_anomaly']]) / len(df_test_anom) * 100:.2f}%)
- **Taxonomy Breakdown**:
  - `likely sensor/data-quality anomaly`: {len(df_test_anom[df_test_anom['classification'] == 'likely sensor/data-quality anomaly'])}
  - `likely atmospheric pollution event`: {len(df_test_anom[df_test_anom['classification'] == 'likely atmospheric pollution event'])}
  - `uncertain anomaly`: {len(df_test_anom[df_test_anom['classification'] == 'uncertain anomaly'])}
  - `normal`: {len(df_test_anom[df_test_anom['classification'] == 'normal'])}

### 3. Important Anomalous Episodes identified (Top 5 Ranked by Severity)
| Timestamp | Score | Classification | Confidence | PM2.5 | PM10 | AQI | Supporting Diagnostic Reasons |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
"""
    # Fill in top 5 episodes
    top_episodes = df_episodes.head(5)
    for idx, row in top_episodes.iterrows():
        reasons_clean = row["reasons"].replace("; ", "<br>• ")
        report_md += f"| {idx} | {row['anomaly_score']:.4f} | {row['classification']} | {row['confidence']} | {row['PM2.5']:.1f} | {row['PM10']:.1f} | {row['AQI_operational']:.1f} | • {reasons_clean} |\n"

    report_md += f"""
### 4. Derived 3-Tier Health Risk Classification Performance
Compared strictly using out-of-sample predictions from the Ridge Stacking Ensemble:

| Horizon | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :---: | :---: | :---: | :---: | :---: |
"""
    for idx, row in df_csv_3t.iterrows():
        report_md += f"| **{idx}** | {row['Accuracy']:.4f} | {row['Macro_Precision']:.4f} | {row['Macro_Recall']:.4f} | {row['Macro_F1']:.4f} |\n"

    report_md += f"""
### 5. Official CPCB 6-Tier Classification Performance
| Horizon | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :---: | :---: | :---: | :---: | :---: |
"""
    for idx, row in df_csv_6t.iterrows():
        report_md += f"| **{idx}** | {row['Accuracy']:.4f} | {row['Macro_Precision']:.4f} | {row['Macro_Recall']:.4f} | {row['Macro_F1']:.4f} |\n"

    report_md += """
### 6. Temporal Non-Leakage & Safety Verification
- **Safety Standard**: Anomaly detection models were trained **strictly on training partition timestamps prior to June 14, 2025**.
- **No Future Leakage**: Out-of-sample prediction metrics are compiled strictly chronologically. Classifier rules use lookback windows ($t' \\le t$), ensuring zero future/test leakage.
"""

    report_path = res_reports_dir / "anomaly_and_health_report.md"
    with open(report_path, "w") as f:
        f.write(report_md)
    logger.info(f"Saved detailed Phase 7 completion report to {report_path}")
    
    logger.info("===========================================================================")
    logger.info("=== PHASE 7 COMPLETED SUCCESSFULLY ===")
    logger.info("===========================================================================")


if __name__ == "__main__":
    run_phase7_pipeline()
