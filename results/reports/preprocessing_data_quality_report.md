# Phase 3: Data Preprocessing & Non-Leaking Feature Engineering Report

## Station: Kasturi Nagar, Bengaluru (`blr-kasturi-nagar-kspcb-2024-25`)

### 1. Preprocessing Summary

- **Raw Input Records**: 70,177 15-minute observations
- **Hourly Grid Total Hours**: 17,544 hours (2024-01-01 00:00:00+00:00 to 2025-12-31 23:00:00+00:00)
- **Interpolation Strategy**: Time-weighted linear interpolation for short gaps (max gap $\le 3$h); boundaries of long missing periods preserved.
- **Spike Preservation**: Genuine atmospheric pollution spikes preserved intact; physical lower bounds clamped to 0.0.
- **Wind Vectorization**: Decomposed Wind Speed ($WS$) and Wind Direction ($WD$) into orthogonal Cartesian components ($U_{wind}, V_{wind}$).

### 2. Operational Hourly AQI Target Statistics

- **Mean Operational AQI**: 77.73
- **Median Operational AQI**: 58.90
- **Standard Deviation**: 55.90
- **Min / Max AQI**: 21.4 / 500.0
- **25th / 75th Percentiles**: 49.4 / 84.7

### 3. Chronological Dataset Partitioning

| Partition | Sample Count | Percentage | Start Timestamp | End Timestamp |
| :--- | :--- | :--- | :--- | :--- |
| **Train** | 7,473 | 69.99% | `2024-01-04 00:00:00+00:00` | `2025-06-14 10:00:00+00:00` |
| **Val** | 1,602 | 15.0% | `2025-06-14 11:00:00+00:00` | `2025-09-15 09:00:00+00:00` |
| **Test** | 1,602 | 15.0% | `2025-09-15 10:00:00+00:00` | `2025-12-31 23:00:00+00:00` |

### 4. Multi-Horizon Dataset Alignment

| Horizon ($h$) | Target Label | Aligned Samples | Feature Count | Target Mean $\pm$ Std | Target Range |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1h** | `AQI_operational_h1` | 10,665 | 314 | 79.94 $\pm$ 49.89 | [22.2, 500.0] |
| **3h** | `AQI_operational_h3` | 10,641 | 314 | 79.67 $\pm$ 49.14 | [22.2, 500.0] |
| **6h** | `AQI_operational_h6` | 10,604 | 314 | 79.54 $\pm$ 48.83 | [22.2, 500.0] |
| **12h** | `AQI_operational_h12` | 10,537 | 314 | 79.36 $\pm$ 48.64 | [22.2, 500.0] |
| **24h** | `AQI_operational_h24` | 10,434 | 314 | 79.97 $\pm$ 50.37 | [22.2, 500.0] |
| **48h** | `AQI_operational_h48` | 10,328 | 314 | 79.89 $\pm$ 50.58 | [21.4, 500.0] |
| **72h** | `AQI_operational_h72` | 10,263 | 314 | 80.07 $\pm$ 51.65 | [21.4, 500.0] |
| **168h** | `AQI_operational_h168` | 10,089 | 314 | 79.9 $\pm$ 51.42 | [21.4, 500.0] |

### 5. Strict Temporal Non-Leakage Audit

- **Causal Invariant**: For any sample at time $t$, feature vector $X_t$ incorporates only historical observations at $t' \le t$.
- **Lag Invariant**: Verified that $X_t[\text{col\_lag\_}k] = x_{t-k}$ across all lag indices ($k \in [1, 2, 3, 6, 12, 24, 48, 72]$).
- **Rolling Invariant**: Verified that rolling statistics use strictly backward-looking windows (`center=False`, interval $[t-W+1, t]$).
- **Partition Invariant**: Chronological boundary strictly verified: $\max(\text{Train}) < \min(\text{Validation}) < \max(\text{Validation}) < \min(\text{Test})$. Zero shuffling or forward leakage.

### 6. Validation Suite Results on Cleaned Series

```json
{
  "timestamps": {
    "is_monotonic_increasing": true,
    "has_duplicate_timestamps": false,
    "duplicate_count": 0,
    "start_time": "2024-01-01 00:00:00+00:00",
    "end_time": "2025-12-31 23:00:00+00:00",
    "total_records": 17544,
    "expected_hourly_slots": 17544,
    "missing_hourly_slots": 0,
    "temporal_completeness_pct": 100.0
  },
  "physical_bounds": {
    "PM2.5": {
      "standard_variable": "PM2.5",
      "min_bound": 0.0,
      "max_bound": 1000.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 16062,
      "missing_count": 1482,
      "missing_pct": 8.45
    },
    "PM10": {
      "standard_variable": "PM10",
      "min_bound": 0.0,
      "max_bound": 1500.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 16420,
      "missing_count": 1124,
      "missing_pct": 6.41
    },
    "NO2": {
      "standard_variable": "NO2",
      "min_bound": 0.0,
      "max_bound": 1000.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 15869,
      "missing_count": 1675,
      "missing_pct": 9.55
    },
    "NH3": {
      "standard_variable": "NH3",
      "min_bound": 0.0,
      "max_bound": 2000.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 15863,
      "missing_count": 1681,
      "missing_pct": 9.58
    },
    "SO2": {
      "standard_variable": "SO2",
      "min_bound": 0.0,
      "max_bound": 1500.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 16305,
      "missing_count": 1239,
      "missing_pct": 7.06
    },
    "CO": {
      "standard_variable": "CO",
      "min_bound": 0.0,
      "max_bound": 50.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 16589,
      "missing_count": 955,
      "missing_pct": 5.44
    },
    "O3": {
      "standard_variable": "O3",
      "min_bound": 0.0,
      "max_bound": 1000.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 15812,
      "missing_count": 1732,
      "missing_pct": 9.87
    },
    "Temperature": {
      "standard_variable": "Temperature",
      "min_bound": -10.0,
      "max_bound": 55.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 16161,
      "missing_count": 1383,
      "missing_pct": 7.88
    },
    "RH": {
      "standard_variable": "RH",
      "min_bound": 0.0,
      "max_bound": 100.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 15432,
      "missing_count": 2112,
      "missing_pct": 12.04
    },
    "WS": {
      "standard_variable": "WS",
      "min_bound": 0.0,
      "max_bound": 40.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 16161,
      "missing_count": 1383,
      "missing_pct": 7.88
    },
    "WD": {
      "standard_variable": "WD",
      "min_bound": 0.0,
      "max_bound": 360.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 16161,
      "missing_count": 1383,
      "missing_pct": 7.88
    }
  },
  "pm_consistency": {
    "valid_simultaneous_hours": 16059,
    "pm25_exceeds_pm10_violations": 23,
    "violation_pct": 0.14,
    "mean_pm25_to_pm10_ratio": 0.51,
    "median_pm25_to_pm10_ratio": 0.483
  }
}
```
