# Phase 7 Report: Contextual Anomaly Detection and Health Risk Classification

## Station: Kasturi Nagar, Bengaluru (`blr-kasturi-nagar-kspcb-2024-25`)

### 1. Methodology & Modeling Design
1. **Multivariate Isolation Forest (Statistical Outlier Detector)**:
   - Fitted strictly on the training partition ($t \le 2025-05-18 20:00:00+00:00$) to maintain complete chronological separation and prevent test data leakage.
   - Fitted on 9 observed/operational features: `PM2.5`, `PM10`, `NO2`, `SO2`, `CO`, `O3`, `NH3`, `AQI_operational`, and `PM_ratio`.
   - Continuous anomaly score and binary flag generated for the test period ($t \ge 2025-08-30 09:00:00+00:00$).
2. **Contextual Anomaly Classifier**:
   - Secondary diagnostic logic engine analyzing:
     - Particulate ratio sanity ($PM_{2.5} \le PM_{10}$ within tolerance).
     - Temporal step jump (unphysical single-hour PM2.5 spike $> 200 \mu g/m^3$).
     - Sensor flatline (identical positive PM2.5 value repeated for $\ge 6$ consecutive hours).
     - Multi-pollutant combustion signature co-elevation ($NO_2, CO, PM_{2.5}$ simultaneous surges).
     - Meteorological context (calm wind $\le 1.5$ m/s support accumulation; high wind $> 6$ m/s is anomalous).
   - Standardized 3-tier anomaly taxonomy: `likely sensor/data-quality anomaly`, `likely atmospheric pollution event`, and `uncertain anomaly`.
3. **Derived Health-Risk Classifications**:
   - Continuous true and forecast AQI mapped to official CPCB 6-Tier Categories (*Good, Satisfactory, Moderate, Poor, Very Poor, Severe*).
   - Contextual 3-Tier Health-Risk Categories mapped as:
     - **Low Risk**: *Good, Satisfactory* (AQI 0 - 100)
     - **Moderate Risk**: *Moderate, Poor* (AQI 101 - 300)
     - **High Risk**: *Very Poor, Severe* (AQI 301 - 5000)

### 2. Test Anomaly Statistics (Chronological Test Set)
- **Total Test Samples**: 2967
- **Flagged Statistical Anomalies**: 23 (0.78%)
- **Taxonomy Breakdown**:
  - `likely sensor/data-quality anomaly`: 0
  - `likely atmospheric pollution event`: 19
  - `uncertain anomaly`: 4
  - `normal`: 2944

### 3. Important Anomalous Episodes identified (Top 5 Ranked by Severity)
| Timestamp | Score | Classification | Confidence | PM2.5 | PM10 | AQI | Supporting Diagnostic Reasons |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 2025-10-20 22:00:00+00:00 | -0.0701 | likely atmospheric pollution event | High | 117.1 | 230.1 | 290.5 | • Physically consistent PM2.5/PM10 particulate ratio<br>• Multi-pollutant co-elevation detected (2 concurrent criteria pollutants elevated)<br>• Calm atmospheric stagnation (Wind Speed: 1.4 m/s) supports genuine pollutant accumulation |
| 2025-10-20 23:00:00+00:00 | -0.0649 | likely atmospheric pollution event | Medium | 112.4 | 225.4 | 274.8 | • Physically consistent PM2.5/PM10 particulate ratio<br>• Multi-pollutant co-elevation detected (2 concurrent criteria pollutants elevated) |
| 2025-10-20 21:00:00+00:00 | -0.0579 | likely atmospheric pollution event | Medium | 100.6 | 196.3 | 235.8 | • Physically consistent PM2.5/PM10 particulate ratio<br>• Calm atmospheric stagnation (Wind Speed: 1.2 m/s) supports genuine pollutant accumulation |
| 2025-10-21 02:00:00+00:00 | -0.0512 | likely atmospheric pollution event | Medium | 86.5 | 194.0 | 188.4 | • Physically consistent PM2.5/PM10 particulate ratio<br>• Multi-pollutant co-elevation detected (2 concurrent criteria pollutants elevated) |
| 2025-10-21 01:00:00+00:00 | -0.0477 | likely atmospheric pollution event | Medium | 86.9 | 194.6 | 189.6 | • Physically consistent PM2.5/PM10 particulate ratio<br>• Multi-pollutant co-elevation detected (2 concurrent criteria pollutants elevated) |

### 4. Derived 3-Tier Health Risk Classification Performance
Compared strictly using out-of-sample predictions from the Ridge Stacking Ensemble:

| Horizon | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :---: | :---: | :---: | :---: | :---: |
| **1h** | 0.9897 | 0.5809 | 0.5142 | 0.5421 |
| **3h** | 0.9837 | 0.6612 | 0.3478 | 0.3584 |
| **6h** | 0.9761 | 0.3291 | 0.3296 | 0.3293 |
| **12h** | 0.9871 | 0.5515 | 0.3701 | 0.3947 |
| **24h** | 0.9776 | 0.3259 | 0.3333 | 0.3296 |
| **48h** | 0.9627 | 0.3242 | 0.3298 | 0.3270 |
| **72h** | 0.7315 | 0.3221 | 0.2502 | 0.2816 |
| **168h** | 0.9641 | 0.3214 | 0.3333 | 0.3272 |

### 5. Official CPCB 6-Tier Classification Performance
| Horizon | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :---: | :---: | :---: | :---: | :---: |
| **1h** | 0.9625 | 0.2502 | 0.2402 | 0.2445 |
| **3h** | 0.9608 | 0.3268 | 0.1754 | 0.1800 |
| **6h** | 0.9619 | 0.2650 | 0.3173 | 0.2854 |
| **12h** | 0.9765 | 0.3788 | 0.3318 | 0.3239 |
| **24h** | 0.9699 | 0.1616 | 0.1667 | 0.1641 |
| **48h** | 0.9523 | 0.1621 | 0.1633 | 0.1627 |
| **72h** | 0.7291 | 0.1610 | 0.1247 | 0.1406 |
| **168h** | 0.9641 | 0.1607 | 0.1667 | 0.1636 |

### 6. Temporal Non-Leakage & Safety Verification
- **Safety Standard**: Anomaly detection models were trained **strictly on training partition timestamps prior to June 14, 2025**.
- **No Future Leakage**: Out-of-sample prediction metrics are compiled strictly chronologically. Classifier rules use lookback windows ($t' \le t$), ensuring zero future/test leakage.
