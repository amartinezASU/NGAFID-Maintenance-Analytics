# Feature Definitions and Validation

**DAT 490 Capstone · Pilot feature set v1 · Reviewed October 31, 2026**

> Features are summaries calculated from real recorded measurements. They are not synthetic sensor observations, confirmed fault indicators, or automatically business KPIs. Original readings remain unchanged.

## Contents

1. [Scope and verified results](#1-scope-and-verified-results)
2. [Feature definitions](#2-feature-definitions)
3. [Missing values and eligibility](#3-missing-values-and-eligibility)
4. [Output files and relationships](#4-output-files-and-relationships)
5. [Validation evidence](#5-validation-evidence)
6. [Interpretation and remaining work](#6-interpretation-and-remaining-work)

## 1. Scope and verified results

All local paths below are relative to **NGAFID Maintenance Analytics**.

| Item | Verified pilot result |
| :--- | :--- |
| Builder | `src/build_features.py` |
| Selected associations | 20, listed in `docs/pilot_flight_ids.csv` |
| Input sensor records | 68,423 rows in the extracted flight files |
| Measured channels | 23, defined in the [data dictionary](data_dictionary.md) |
| Statistics per channel | Four: mean, sample standard deviation, minimum, maximum |
| Distinct feature names | 92 = 23 channels × 4 statistics |
| Feature records | 1,840 = 20 associations × 92 feature names |
| Defined feature values | 1,760 |
| Undefined feature values | 80, retained as missing |
| Eligible feature records | 1,744 |
| Ineligible feature records | 96: 80 undefined and 16 defined but below the coverage rule |
| Duplicate `(flight_id, feature)` keys | 0 |
| Independent source checks | 6 of 6 passed |

These are **pilot results, not full-source results**. All 20 selected associations belong to `intake gasket leak/damage` (`c_28`). Timing categories are nine `before`, six `after`, and five `same`. This deterministic first-20-ID pilot tests the workflow; it is not a representative research sample.

### Input lineage

- Original source: `data/raw/all_flights/one_parq/` and `flight_header.csv`.
- Extracted inputs: `data/derived/flights/<Master Index>.parquet`.
- Selection and extraction counts: `reports/pilot_extraction_manifest.csv`.
- Prior quality checks: `reports/quality_by_sensor.csv` and `quality_by_flight.csv`.
- Channel schema: `reports/inspection/sensor_types.csv`.
- Download provenance: [source register](source_register.md).

The builder checks that each extracted file has the expected ID and row count, contains no duplicate flight/timestep keys, and agrees with the prior quality report's recorded and finite-value counts.

## 2. Feature definitions

### Grain and naming

**One feature record = one flight association + one sensor + one statistic.**

The output key is `(flight_id, feature)`. `flight_id` is the original `Master Index`; it is not an aircraft ID or a chronological flight number.

Feature names preserve the original sensor name and use a double underscore:

```text
<original_sensor_name>__<statistic>

E1 OilT__mean
E1 OilT__std
E1 OilT__min
E1 OilT__max
```

The four statistics summarize the entire recorded sequence for an association. Counts accompany every feature; they are not additional sensor-feature names.

### Formulas

For one association and sensor, let `N` be the number of recorded rows, and let `x_1 ... x_n` be its finite readings. A finite reading is numeric, not missing/NaN, and neither positive nor negative infinity. Zero is retained.

| Field or statistic | Formula / definition | Minimum requirement |
| :--- | :--- | :--- |
| `n_total` | `N`, the number of recorded rows for the association | Nonempty input file |
| `n_observed` | `n`, the number of finite readings for this sensor | May be zero |
| Coverage | `n / N`; displayed percentage is `100 × n / N` | `N > 0` |
| `mean` | `sum(x_i) / n` | At least one finite reading |
| `std` | `sqrt(sum((x_i - mean)^2) / (n - 1))` | At least two finite readings |
| `min` | Smallest finite reading | At least one finite reading |
| `max` | Largest finite reading | At least one finite reading |

The builder uses pandas `std(ddof=1)`, the **sample** standard deviation. It describes variation within the recording; it is not the standard error of the mean or a count of independent flights. See [pandas standard deviation](https://pandas.pydata.org/docs/reference/api/pandas.Series.std.html).

### Units

Mean, standard deviation, minimum, and maximum retain the original sensor's units. No unit conversion is performed. Where the stored unit or scale is unverified, it remains unconfirmed in the [dictionary](data_dictionary.md); do not add assumed Fahrenheit, Celsius, feet, or pressure units to a chart. Counts describe recorded observations, not confirmed elapsed seconds.

## 3. Missing values and eligibility

### Calculation policy

- Missing and infinite inputs do not enter the statistics. The saved sensor files are not modified.
- Missing readings are not replaced with zeros, means, medians, interpolation, or generated observations.
- With no finite readings, all four statistics remain undefined.
- With exactly one finite reading, mean/min/max can be calculated, but sample standard deviation remains undefined.
- Undefined values are written as empty CSV fields. They must become SQL `NULL`, not zero, during database import.
- A finite value is not necessarily physically valid. Calibration errors, unrecognized sentinel codes, implausible ranges, and operating-condition effects require separate checks.

### Eligibility rule

```text
eligible_for_analysis =
    (n_observed / n_total >= 0.90)
    AND the calculated statistic is finite
```

The 90% threshold is an **analyst policy**, not an aircraft safety limit. It is evaluated before display rounding; `finite_coverage_pct` is saved to four decimal places. The policy should later be tested for sensitivity.

Ineligible summaries remain in `features_long.csv` so the full build can be audited. Their flags are stored separately in `feature_quality.csv`. No whole flight association or raw row is automatically discarded by this feature-building step.

When preparing an analysis or model, apply eligibility for the **selected features**, document the resulting cohort, and report exclusions. Do not require every possible sensor merely because it appears in this exploratory feature set. Refer to the [quality policy](quality_policy.md).

## 4. Output files and relationships

### Calculated features — `data/derived/features_long.csv`

| Column | Meaning |
| :--- | :--- |
| `flight_id` | Source `Master Index` |
| `feature` | Original sensor name plus `__mean`, `__std`, `__min`, or `__max` |
| `value` | Calculated statistic; blank when undefined |
| `n_observed` | Finite readings used for this sensor |
| `n_total` | Recorded rows for the association |

This five-column order matches the guide's PostgreSQL feature-table design. All 1,840 records are preserved, including ineligible and undefined summaries.

### Maintenance metadata — `data/derived/flight_meta.csv`

| Column | Meaning |
| :--- | :--- |
| `flight_id` | Source `Master Index` |
| `before_after` | Source maintenance-timing category |
| `date_diff` | Unchanged source offset field; precise calculation and units remain unconfirmed |
| `flight_length` | Unchanged source flight-length field; do not assume elapsed duration |
| `maintenance_label` | Readable source `label` |

This file contains 20 rows. The corresponding `cluster` code remains available in the extracted sensor files; it is not a measured feature. The full-source one-to-one code/label mapping is documented in the dictionary.

### Feature eligibility — `reports/feature_quality.csv`

Contains 1,840 rows with `flight_id`, `feature`, `finite_coverage_pct`, and `eligible_for_analysis`.

**Join this file to features on both `flight_id` AND `feature`.** Joining on flight ID alone would multiply records. Metadata joins to features on `flight_id` as a many-to-one relationship.

### Independent checks — `reports/feature_validation.csv`

Contains six rows with `flight_id`, `sensor`, `check`, `feature_value`, `source_value`, and `passed`. This audit is not a feature table and should not be appended to feature records.

## 5. Validation evidence

### Automated source-to-feature comparison

The builder compares two routes for **Master Index 1, `E1 OilT`**:

1. pandas summaries from the saved complete extracted association.
2. A filtered read of the original source through PyArrow, followed by NumPy counts/statistics.

| Check | Saved feature / count | Raw-source reference | Result |
| :--- | ---: | ---: | :--- |
| Recorded rows | 4,723 | 4,723 | Pass |
| Finite readings | 4,723 | 4,723 | Pass |
| Mean | 138.07419648528477 | 138.07419648528477 | Pass |
| Sample standard deviation | 29.844460419143065 | 29.844460419143065 | Pass |
| Minimum | 62.99 | 62.99 | Pass |
| Maximum | 172.57 | 172.57 | Pass |

The comparison uses `np.isclose` with relative and absolute tolerances of `1e-10`. Matching undefined values are permitted by the comparison, but do not make a feature eligible. Six checks for one sensor/association validate that example; they do not establish every feature's physical validity.

### Manual notebook inspection

Saved outputs in `notebooks/explore_pilot.ipynb` confirm that the user inspected the first ten timestep/oil-temperature rows, then calculated counts and the mean over the **entire** recording:

- Recorded rows: **4,723**.
- Finite readings: **4,723**.
- Explicit `math.fsum(readings) / count` result: **138.0741964852848**.
- Saved feature mean: **138.07419648528477**.

These recorded results agree within the same numerical tolerance; the final-decimal difference is floating-point rounding. This documents the saved count/mean inspection, not an unobserved manual check of every feature.

## 6. Interpretation and remaining work

### What this feature set can support

The summaries can support descriptive comparisons and carefully evaluated retrospective classification. A feature describes recorded behavior; it does not by itself establish abnormality, maintenance need, causation, or future failure.

Whole-recording means and extremes include later measurements. They must **not** be used as early-flight forecasting inputs where those future readings would be unavailable. Forecasting requires time-ordered windows and targets constructed without crossing flight boundaries.

Operating conditions and recording length can influence these statistics. Consider flight phase, RPM, airspeed, temperature, coverage, and available context before interpreting group differences. A 14-row recording and a 6,525-row recording do not provide equivalent evidence merely because both have a mean.

### Remaining work before research conclusions

- Expand beyond the deterministic 20-association, single-issue pilot using a documented source scope or sampling plan.
- Audit duplicate feature vectors and, where feasible, repeated physical-flight sequences across different associations before defining training/test independence.
- Keep full association sequences together during evaluation and document remaining identity limitations.
- Review selected-feature eligibility and the sensitivity of the 90% coverage policy.
- Resolve unconfirmed source units and metadata definitions.
- Treat the guide's cylinder-temperature spread extension as **not yet implemented** in this version. It requires simultaneous finite readings from all four relevant channels and its own eligible-row counts.
- A full-source feature build, windowed time-series features, trained models, and model-performance results are **not part of this pilot version**.

**Downstream plan:** PostgreSQL will store curated metadata, features, and quality information. Tableau will provide dashboards. Creating a database or dashboard does not change the scope or validation limits of these pilot features.
