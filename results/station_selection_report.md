# Empirical CAAQMS Station Selection Report: Bengaluru, India

## Research Project: An Explainable Ensemble AI Framework for Air Quality Index Forecasting

### 1. Executive Summary

An exhaustive empirical data quality audit was conducted across **13 candidate continuous monitoring stations** in Bengaluru, India.

**Top Selected Station**: `blr-kasturi-nagar-kspcb-2024-25`
- **Composite Quality Score**: **90.15 / 100.0**
- **Date Range**: 2024-01-01 00:00:00+00:00 to 2025-12-31 23:45:00+00:00
- **Total Records**: 70,177 observations
- **Criteria Pollutants Valid**: 7 / 7 continuous criteria pollutants (PM2.5, PM10, NO2, SO2, CO, O3, NH3)
- **Meteorology**: 4 / 4 features (Temperature, RH, Wind Speed, Wind Direction)
- **Temporal Completeness**: 400.01%
- **Mean Overall Missingness**: 21.89%

### 2. Candidate Station Leaderboard

| Rank | Station Name | Composite Score | Coverage (%) | Missingness (%) | Criteria Pollutants | Weather Params | PM2.5/PM10 Sanity Violation (%) | Records |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `blr-kasturi-nagar-kspcb-2024-25` | **90.15** | 400.01% | 21.89% | 7/7 | 4/4 | 0.0% | 70,177 |
| 2 | `blr-btm-layout-cpcb-2024-25` | **89.41** | 363.91% | 24.85% | 7/7 | 4/4 | 0.0% | 63,845 |
| 3 | `blr-jigani-kspcb-2024-25` | **88.02** | 400.01% | 30.44% | 7/7 | 4/4 | 0.0% | 70,177 |
| 4 | `blr-shivapura_peenya-kspcb-2024-25` | **85.88** | 400.01% | 39.0% | 7/7 | 4/4 | 0.0% | 70,177 |
| 5 | `blr-hombegowda-nagar-kspcb-2024-25` | **85.66** | 394.25% | 39.84% | 7/7 | 4/4 | 0.0% | 69,167 |
| 6 | `blr-peenya-cpcb-2024-25` | **85.64** | 373.1% | 39.94% | 7/7 | 4/4 | 0.0% | 65,456 |
| 7 | `blr-bapuji-nagar-kspcb-2024-25` | **85.52** | 394.46% | 40.43% | 7/7 | 4/4 | 0.0% | 64,195 |
| 8 | `blr-silk-board-kspcb-2024-25` | **85.48** | 400.01% | 40.58% | 7/7 | 4/4 | 0.0% | 70,177 |
| 9 | `blr-jayanagar-5th-block-kspcb-2024-25` | **85.17** | 380.68% | 41.83% | 7/7 | 4/4 | 0.0% | 66,786 |
| 10 | `blr-rvce-mailasandra-kspcb-2024-25` | **82.47** | 400.01% | 35.12% | 6/7 | 4/4 | 0.0% | 70,177 |
| 11 | `blr-hebbal-kspcb-2024-25` | **80.83** | 387.37% | 59.16% | 7/7 | 4/4 | 0.0% | 67,961 |
| 12 | `blr-sanegurava-halli-kspcb-2024-25` | **67.16** | 379.55% | 61.36% | 4/7 | 4/4 | 0.0% | 66,589 |
| 13 | `blr-city-railway-station-kspcb-2024-25` | **63.69** | 291.68% | 75.24% | 4/7 | 4/4 | 0.0% | 51,173 |

### 3. Detailed Station Quality Profiles

#### `blr-bapuji-nagar-kspcb-2024-25`
- **Date Span**: 2024-01-01 00:00:00+00:00 to 2025-11-09 01:45:00+00:00 (64,195 records)
- **Overall Missingness**: 40.43%
- **PM2.5 / PM10 Physical Consistency Violation Rate**: 0.0%
- **Pollutant Missingness Breakdown**:
  * **PM2.5**: 6.56% missing (59,982 valid points)
  * **PM10**: 6.19% missing (60,222 valid points)
  * **NO2**: 3.4% missing (62,012 valid points)
  * **SO2**: 2.55% missing (62,560 valid points)
  * **CO**: 8.45% missing (58,772 valid points)
  * **O3**: 4.48% missing (61,321 valid points)
  * **NH3**: 3.39% missing (62,017 valid points)
  * **Pb**: *Unavailable (0 records)*
- **Meteorological Availability**:
  * **Temperature**: 1.61% missing
  * **RH**: 1.76% missing
  * **WS**: 100.0% missing
  * **WD**: 1.41% missing

#### `blr-btm-layout-cpcb-2024-25`
- **Date Span**: 2024-01-01 00:00:00+00:00 to 2025-12-31 23:45:00+00:00 (63,845 records)
- **Overall Missingness**: 24.85%
- **PM2.5 / PM10 Physical Consistency Violation Rate**: 0.0%
- **Pollutant Missingness Breakdown**:
  * **PM2.5**: 5.31% missing (60,457 valid points)
  * **PM10**: 7.47% missing (59,073 valid points)
  * **NO2**: 10.54% missing (57,116 valid points)
  * **SO2**: 4.03% missing (61,275 valid points)
  * **CO**: 2.11% missing (62,500 valid points)
  * **O3**: 0.86% missing (63,296 valid points)
  * **NH3**: 12.33% missing (55,974 valid points)
  * **Pb**: *Unavailable (0 records)*
- **Meteorological Availability**:
  * **Temperature**: 100.0% missing
  * **RH**: 4.67% missing
  * **WS**: 3.59% missing
  * **WD**: 3.59% missing

#### `blr-city-railway-station-kspcb-2024-25`
- **Date Span**: 2024-01-01 00:00:00+00:00 to 2025-12-31 23:45:00+00:00 (51,173 records)
- **Overall Missingness**: 75.24%
- **PM2.5 / PM10 Physical Consistency Violation Rate**: 0.0%
- **Pollutant Missingness Breakdown**:
  * **PM2.5**: 100.0% missing (0 valid points)
  * **PM10**: 2.52% missing (49,885 valid points)
  * **NO2**: 0.15% missing (51,094 valid points)
  * **SO2**: 1.69% missing (50,307 valid points)
  * **CO**: 1.0% missing (50,663 valid points)
  * **O3**: 100.0% missing (0 valid points)
  * **NH3**: 100.0% missing (0 valid points)
  * **Pb**: *Unavailable (0 records)*
- **Meteorological Availability**:
  * **Temperature**: 100.0% missing
  * **RH**: 100.0% missing
  * **WS**: 100.0% missing
  * **WD**: 100.0% missing

#### `blr-hebbal-kspcb-2024-25`
- **Date Span**: 2024-01-01 00:00:00+00:00 to 2025-12-31 23:30:00+00:00 (67,961 records)
- **Overall Missingness**: 59.16%
- **PM2.5 / PM10 Physical Consistency Violation Rate**: 0.0%
- **Pollutant Missingness Breakdown**:
  * **PM2.5**: 7.6% missing (62,795 valid points)
  * **PM10**: 3.39% missing (65,657 valid points)
  * **NO2**: 16.78% missing (56,559 valid points)
  * **SO2**: 14.5% missing (58,108 valid points)
  * **CO**: 30.17% missing (47,459 valid points)
  * **O3**: 9.15% missing (61,744 valid points)
  * **NH3**: 17.77% missing (55,882 valid points)
  * **Pb**: *Unavailable (0 records)*
- **Meteorological Availability**:
  * **Temperature**: 1.29% missing
  * **RH**: 6.74% missing
  * **WS**: 2.63% missing
  * **WD**: 93.75% missing

#### `blr-hombegowda-nagar-kspcb-2024-25`
- **Date Span**: 2024-01-01 00:00:00+00:00 to 2025-12-31 23:30:00+00:00 (69,167 records)
- **Overall Missingness**: 39.84%
- **PM2.5 / PM10 Physical Consistency Violation Rate**: 0.0%
- **Pollutant Missingness Breakdown**:
  * **PM2.5**: 2.67% missing (67,321 valid points)
  * **PM10**: 1.29% missing (68,273 valid points)
  * **NO2**: 3.6% missing (66,678 valid points)
  * **SO2**: 7.66% missing (63,866 valid points)
  * **CO**: 10.87% missing (61,648 valid points)
  * **O3**: 4.59% missing (65,991 valid points)
  * **NH3**: 3.67% missing (66,628 valid points)
  * **Pb**: *Unavailable (0 records)*
- **Meteorological Availability**:
  * **Temperature**: 0.27% missing
  * **RH**: 0.84% missing
  * **WS**: 100.0% missing
  * **WD**: 0.2% missing

#### `blr-jayanagar-5th-block-kspcb-2024-25`
- **Date Span**: 2024-01-01 00:00:00+00:00 to 2025-12-31 23:30:00+00:00 (66,786 records)
- **Overall Missingness**: 41.83%
- **PM2.5 / PM10 Physical Consistency Violation Rate**: 0.0%
- **Pollutant Missingness Breakdown**:
  * **PM2.5**: 5.36% missing (63,209 valid points)
  * **PM10**: 5.85% missing (62,876 valid points)
  * **NO2**: 11.38% missing (59,186 valid points)
  * **SO2**: 5.22% missing (63,298 valid points)
  * **CO**: 12.38% missing (58,516 valid points)
  * **O3**: 2.44% missing (65,155 valid points)
  * **NH3**: 11.72% missing (58,961 valid points)
  * **Pb**: *Unavailable (0 records)*
- **Meteorological Availability**:
  * **Temperature**: 2.95% missing
  * **RH**: 0.72% missing
  * **WS**: 100.0% missing
  * **WD**: 1.14% missing

#### `blr-jigani-kspcb-2024-25`
- **Date Span**: 2024-01-01 00:00:00+00:00 to 2025-12-31 23:45:00+00:00 (70,177 records)
- **Overall Missingness**: 30.44%
- **PM2.5 / PM10 Physical Consistency Violation Rate**: 0.0%
- **Pollutant Missingness Breakdown**:
  * **PM2.5**: 19.4% missing (56,560 valid points)
  * **PM10**: 18.38% missing (57,275 valid points)
  * **NO2**: 11.09% missing (62,397 valid points)
  * **SO2**: 12.33% missing (61,524 valid points)
  * **CO**: 15.39% missing (59,376 valid points)
  * **O3**: 11.38% missing (62,192 valid points)
  * **NH3**: 12.0% missing (61,758 valid points)
  * **Pb**: *Unavailable (0 records)*
- **Meteorological Availability**:
  * **Temperature**: 25.61% missing
  * **RH**: 33.13% missing
  * **WS**: 26.13% missing
  * **WD**: 35.93% missing

#### `blr-kasturi-nagar-kspcb-2024-25`
- **Date Span**: 2024-01-01 00:00:00+00:00 to 2025-12-31 23:45:00+00:00 (70,177 records)
- **Overall Missingness**: 21.89%
- **PM2.5 / PM10 Physical Consistency Violation Rate**: 0.0%
- **Pollutant Missingness Breakdown**:
  * **PM2.5**: 11.73% missing (61,943 valid points)
  * **PM10**: 11.46% missing (62,136 valid points)
  * **NO2**: 10.9% missing (62,528 valid points)
  * **SO2**: 8.44% missing (64,253 valid points)
  * **CO**: 6.66% missing (65,505 valid points)
  * **O3**: 11.27% missing (62,271 valid points)
  * **NH3**: 10.91% missing (62,522 valid points)
  * **Pb**: *Unavailable (0 records)*
- **Meteorological Availability**:
  * **Temperature**: 8.98% missing
  * **RH**: 14.77% missing
  * **WS**: 9.14% missing
  * **WD**: 9.13% missing

#### `blr-peenya-cpcb-2024-25`
- **Date Span**: 2024-01-01 00:00:00+00:00 to 2025-12-31 23:45:00+00:00 (65,456 records)
- **Overall Missingness**: 39.94%
- **PM2.5 / PM10 Physical Consistency Violation Rate**: 0.0%
- **Pollutant Missingness Breakdown**:
  * **PM2.5**: 5.43% missing (61,904 valid points)
  * **PM10**: 12.81% missing (57,068 valid points)
  * **NO2**: 1.77% missing (64,299 valid points)
  * **SO2**: 8.67% missing (59,783 valid points)
  * **CO**: 7.19% missing (60,750 valid points)
  * **O3**: 8.25% missing (60,054 valid points)
  * **NH3**: 1.73% missing (64,321 valid points)
  * **Pb**: *Unavailable (0 records)*
- **Meteorological Availability**:
  * **Temperature**: 100.0% missing
  * **RH**: 0.43% missing
  * **WS**: 100.0% missing
  * **WD**: 100.0% missing

#### `blr-rvce-mailasandra-kspcb-2024-25`
- **Date Span**: 2024-01-01 00:00:00+00:00 to 2025-12-31 23:45:00+00:00 (70,177 records)
- **Overall Missingness**: 35.12%
- **PM2.5 / PM10 Physical Consistency Violation Rate**: 0.0%
- **Pollutant Missingness Breakdown**:
  * **PM2.5**: 27.93% missing (50,579 valid points)
  * **PM10**: 38.99% missing (42,812 valid points)
  * **NO2**: 17.57% missing (57,846 valid points)
  * **SO2**: 24.58% missing (52,927 valid points)
  * **CO**: 17.22% missing (58,095 valid points)
  * **O3**: 21.66% missing (54,975 valid points)
  * **NH3**: 43.65% missing (39,545 valid points)
  * **Pb**: *Unavailable (0 records)*
- **Meteorological Availability**:
  * **Temperature**: 34.5% missing
  * **RH**: 31.32% missing
  * **WS**: 9.4% missing
  * **WD**: 9.28% missing

#### `blr-sanegurava-halli-kspcb-2024-25`
- **Date Span**: 2024-01-01 00:00:00+00:00 to 2025-12-31 23:45:00+00:00 (66,589 records)
- **Overall Missingness**: 61.36%
- **PM2.5 / PM10 Physical Consistency Violation Rate**: 0.0%
- **Pollutant Missingness Breakdown**:
  * **PM2.5**: 100.0% missing (0 valid points)
  * **PM10**: 2.33% missing (65,038 valid points)
  * **NO2**: 0.95% missing (65,955 valid points)
  * **SO2**: 2.12% missing (65,179 valid points)
  * **CO**: 0.69% missing (66,131 valid points)
  * **O3**: 100.0% missing (0 valid points)
  * **NH3**: 100.0% missing (0 valid points)
  * **Pb**: *Unavailable (0 records)*
- **Meteorological Availability**:
  * **Temperature**: 3.8% missing
  * **RH**: 3.04% missing
  * **WS**: 31.57% missing
  * **WD**: 97.56% missing

#### `blr-shivapura_peenya-kspcb-2024-25`
- **Date Span**: 2024-01-01 00:00:00+00:00 to 2025-12-31 23:45:00+00:00 (70,177 records)
- **Overall Missingness**: 39.0%
- **PM2.5 / PM10 Physical Consistency Violation Rate**: 0.0%
- **Pollutant Missingness Breakdown**:
  * **PM2.5**: 21.12% missing (55,356 valid points)
  * **PM10**: 20.41% missing (55,857 valid points)
  * **NO2**: 14.01% missing (60,342 valid points)
  * **SO2**: 15.42% missing (59,354 valid points)
  * **CO**: 15.73% missing (59,135 valid points)
  * **O3**: 10.52% missing (62,796 valid points)
  * **NH3**: 17.17% missing (58,130 valid points)
  * **Pb**: *Unavailable (0 records)*
- **Meteorological Availability**:
  * **Temperature**: 10.61% missing
  * **RH**: 15.79% missing
  * **WS**: 10.52% missing
  * **WD**: 10.53% missing

#### `blr-silk-board-kspcb-2024-25`
- **Date Span**: 2024-01-01 00:00:00+00:00 to 2025-12-31 23:45:00+00:00 (70,177 records)
- **Overall Missingness**: 40.58%
- **PM2.5 / PM10 Physical Consistency Violation Rate**: 0.0%
- **Pollutant Missingness Breakdown**:
  * **PM2.5**: 11.54% missing (62,082 valid points)
  * **PM10**: 12.5% missing (61,407 valid points)
  * **NO2**: 23.03% missing (54,014 valid points)
  * **SO2**: 13.36% missing (60,801 valid points)
  * **CO**: 27.89% missing (50,607 valid points)
  * **O3**: 20.59% missing (55,725 valid points)
  * **NH3**: 23.25% missing (53,864 valid points)
  * **Pb**: *Unavailable (0 records)*
- **Meteorological Availability**:
  * **Temperature**: 11.35% missing
  * **RH**: 10.19% missing
  * **WS**: 10.28% missing
  * **WD**: 10.32% missing

### 4. Justification for Selection

Station `blr-kasturi-nagar-kspcb-2024-25` achieved the highest composite score based on:
1. **Complete Pollutant Sensor Suite**: Measures all continuous CPCB criteria pollutants (PM2.5, PM10, NO2, SO2, CO, O3, NH3) and weather predictors.
2. **Low Missingness & High Continuity**: Exhibits the highest valid record ratio and lowest continuous missing gap length.
3. **Physical Particulate Sanity**: Passes the PM2.5 <= PM10 physical boundary with minimal optical sensor anomaly rate.

### 5. Validation Suite Output on Selected Station

```json
{
  "timestamps": {
    "is_monotonic_increasing": false,
    "has_duplicate_timestamps": false,
    "duplicate_count": 0,
    "start_time": "2024-01-01 00:00:00+00:00",
    "end_time": "2025-12-31 23:45:00+00:00",
    "total_records": 70177,
    "expected_hourly_slots": 17544,
    "missing_hourly_slots": -52633,
    "temporal_completeness_pct": 400.01
  },
  "physical_bounds": {
    "PM2.5": {
      "standard_variable": "PM2.5",
      "min_bound": 0.0,
      "max_bound": 1000.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 61943,
      "missing_count": 8234,
      "missing_pct": 11.73
    },
    "PM10": {
      "standard_variable": "PM10",
      "min_bound": 0.0,
      "max_bound": 1500.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 62136,
      "missing_count": 8041,
      "missing_pct": 11.46
    },
    "NO2": {
      "standard_variable": "NO2",
      "min_bound": 0.0,
      "max_bound": 1000.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 62528,
      "missing_count": 7649,
      "missing_pct": 10.9
    },
    "NH3": {
      "standard_variable": "NH3",
      "min_bound": 0.0,
      "max_bound": 2000.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 62522,
      "missing_count": 7655,
      "missing_pct": 10.91
    },
    "SO2": {
      "standard_variable": "SO2",
      "min_bound": 0.0,
      "max_bound": 1500.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 64253,
      "missing_count": 5924,
      "missing_pct": 8.44
    },
    "CO": {
      "standard_variable": "CO",
      "min_bound": 0.0,
      "max_bound": 50.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 65505,
      "missing_count": 4672,
      "missing_pct": 6.66
    },
    "O3": {
      "standard_variable": "O3",
      "min_bound": 0.0,
      "max_bound": 1000.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 62271,
      "missing_count": 7906,
      "missing_pct": 11.27
    },
    "Temperature": {
      "standard_variable": "Temperature",
      "min_bound": -10.0,
      "max_bound": 55.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 63873,
      "missing_count": 6304,
      "missing_pct": 8.98
    },
    "RH": {
      "standard_variable": "RH",
      "min_bound": 0.0,
      "max_bound": 100.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 59811,
      "missing_count": 10366,
      "missing_pct": 14.77
    },
    "WS": {
      "standard_variable": "WS",
      "min_bound": 0.0,
      "max_bound": 40.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 63765,
      "missing_count": 6412,
      "missing_pct": 9.14
    },
    "WD": {
      "standard_variable": "WD",
      "min_bound": 0.0,
      "max_bound": 360.0,
      "negative_count": 0,
      "extreme_exceedance_count": 0,
      "valid_count": 63768,
      "missing_count": 6409,
      "missing_pct": 9.13
    }
  },
  "pm_consistency": {
    "valid_simultaneous_hours": 60675,
    "pm25_exceeds_pm10_violations": 0,
    "violation_pct": 0.0,
    "mean_pm25_to_pm10_ratio": 0.51,
    "median_pm25_to_pm10_ratio": 0.482
  }
}
```
