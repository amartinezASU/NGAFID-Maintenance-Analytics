# NGAFID Data Dictionary

**DAT 490 Capstone · Source-data reference · Reviewed October 30, 2026**

> This document describes actual downloaded files. Proposed clean names are suggestions only: no raw columns, readings, or labels have been changed. Unknown definitions and units remain explicitly unconfirmed.

## Contents

1. [Dataset at a glance](#1-dataset-at-a-glance)
2. [Flight metadata](#2-flight-metadata)
3. [Recorded sensor channels](#3-recorded-sensor-channels)
4. [Sensor identifiers and annotation](#4-sensor-identifiers-and-annotation)
5. [Analysis and modeling rules](#5-analysis-and-modeling-rules)
6. [Open questions](#6-open-questions)
7. [Evidence and verification](#7-evidence-and-verification)

## 1. Dataset at a glance

All paths in this document are relative to **NGAFID Maintenance Analytics**.

| Item | Verified local result |
| :--- | :--- |
| Metadata source | `data/raw/all_flights/flight_header.csv` |
| Sensor source | `data/raw/all_flights/one_parq/` |
| Header records | **28,935** |
| Header structure | Six columns plus the `Master Index` index |
| Sensor records | **112,239,320 stored rows** |
| Parquet files / row groups | **401 / 401** |
| Sensor structure | 23 measured channels, `timestep`, `cluster`, and `Master Index` |
| Header index | `int64`; unique; no missing values; range 1–32,820 |
| Distinct maintenance labels | **36** |

**Counting rule:** Header records, sensor rows, Parquet files, and maintenance events are different units of observation. A unique header index does not establish that every record represents a different physical flight. Nonconsecutive IDs are not, by themselves, missing observations.

### How the tables relate

`Master Index` links one header record to repeated sensor rows. A sensor row represents a recorded timestep for that association. Multiple rows per index are expected. [Repository documentation][R]

### Reading the dictionary

- **Observed** means checked against local files or inspection reports.
- **Documented** means supported by the authors' material.
- **Unconfirmed** means the reviewed evidence does not establish the detail.
- **U** in a sensor unit column means **unconfirmed stored unit or scale**. Do not substitute a customary aviation unit without release-specific evidence.
- Clean names use `snake_case` and deliberately omit unverified units.

## 2. Flight metadata

### 2.1 Field meanings and permitted uses

| Source field | Proposed clean name | Definition / verification status | Permitted use |
| :--- | :--- | :--- | :--- |
| `Master Index` | `flight_index` | Observed record index used to join sensor data. Not an aircraft ID or a verified maintenance-event ID. | Linking and grouping; not a predictor |
| `before_after` | `maintenance_relation` | Source-assigned timing category: `before`, `after`, or `same`. Precise boundary for `same` remains unconfirmed. | Group comparisons or classification target; not a sensor predictor |
| `date_diff` | `maintenance_date_offset` | Maintenance-relative offset field; precise calculation, reference boundary, and units are unconfirmed. | Retrospective analysis / QA only; not a predictor |
| `flight_length` | `source_flight_length` | Source flight-length field. Do not assume it is elapsed seconds, airborne duration, or row count without validation. | QA / recording-length assessment; exclude from initial predictors |
| `label` | `maintenance_issue_label` | Maintenance issue category; example: `intake gasket leak/damage`. | Category summaries or a separately defined target; not a sensor predictor |
| `hierarchy` | `maintenance_issue_group` | Broader maintenance grouping. Meaning documented; handling of blank categories is not established. | Group summaries / annotation only; not a predictor |
| `number_flights_before` | `source_flights_before` | Source ranking/count field. Exact ordering convention and the meaning of `-1` remain unconfirmed. | Retrospective analysis only; not a predictor |

**Evidence:** Source names and example records: [authors' notebook][N]. Issue labels and broader grouping: [paper, §§3.6–3.7][P]. Local types, counts, ranges, and null checks: [L1–L4](#7-evidence-and-verification). Unconfirmed definitions are not asserted by the proposed clean names.

### 2.2 Types, units, and completeness

Missing percentages here are pandas `isna()` results over all **28,935 header records**, not just the 25-row preview. Zero missing values does not establish that all values are valid.

| Source field | Observed type | Units | Missing count | Missing % |
| :--- | :--- | :--- | ---: | ---: |
| `Master Index` | `int64` | Identifier; not a measurement | 0 | 0.00% |
| `before_after` | `str` | Category | 0 | 0.00% |
| `date_diff` | `int64` | Unconfirmed | 0 | 0.00% |
| `flight_length` | `float64` | Unconfirmed | 0 | 0.00% |
| `label` | `str` | Category | 0 | 0.00% |
| `hierarchy` | `str` | Category | 18,354 | **63.43%** |
| `number_flights_before` | `int64` | Unconfirmed count/rank encoding | 0 | 0.00% |

`int64` is a signed 64-bit integer; `float64` is a 64-bit floating-point number. `str` is the string dtype reported by the installed pandas version, not a PostgreSQL column definition.

### 2.3 Observed categories and coding cautions

| `before_after` value | Header records | Interpretation for this project |
| :--- | ---: | :--- |
| `before` | 12,140 | Source pre-maintenance group; not automatically a confirmed faulty flight |
| `after` | 10,291 | Source post-maintenance group; not proof that every system is healthy |
| `same` | 6,504 | Preserve separately until its exact timing definition is verified |
| **Total** | **28,935** | Header record count |

**Do not rebuild these labels from the sign of `date_diff`.** Locally, `date_diff = 0` occurs in **1,976 `before` records** as well as all **6,504 `same` records**. The complete observed offset range is **−108 to 70**, but that range does not prove the units.

| Observed nonmissing `hierarchy` value | Header records |
| :--- | ---: |
| `baffle` | 5,451 |
| `engine` | 2,959 |
| `cylinder` | 1,578 |
| `oil` | 593 |
| Missing | 18,354 |

The paper also describes an `other` grouping. The local file has **no nonmissing literal `other` value**. Do not equate blank values with `other` without evidence. [Paper, §3.7.3][P]

Additional observed values:

- `number_flights_before`: **−1, 0, 1, 2, 3, 4**. Do not treat `−1` as a literal negative number of flights or silently replace it with zero.
- `flight_length`: **12.0–30,059.0** in unconfirmed source units. Do not convert to hours yet.

## 3. Recorded sensor channels

### Shared properties

All 23 channels have observed pandas/Dask type **`float64`**, corresponding to Arrow **`double`** in the local Parquet schema. [L2, L4](#7-evidence-and-verification)

Definitions below paraphrase [the authors' sensor descriptions in Table 1][P]. Each channel is a **candidate sensor input**, subject to quality checks and the chosen research question. A forecast target, such as future oil temperature, must not also be supplied as an input from the future.

**Null percentages** below are `100 × stored null count / 112,239,320`, rounded to four decimal places. They come from complete null-count statistics across all **401 Parquet row groups**; no sensor-value imputation or full in-memory load was performed. These statistics do not detect non-null NaNs, infinities, sentinel codes, implausible readings, or missing timesteps. [L4](#7-evidence-and-verification)

### 3.1 Electrical measurements

| Source field | Proposed clean name | Meaning | Units | Null % |
| :--- | :--- | :--- | :--- | ---: |
| `volt1` | `main_bus_voltage` | Main electrical-bus voltage | U | 0.0152% |
| `volt2` | `essential_bus_voltage` | Essential / standby electrical-bus voltage | U | 4.8983% |
| `amp1` | `main_battery_current` | Main-battery current | U | 0.0244% |
| `amp2` | `standby_battery_current` | Standby-battery current | U | 4.9067% |

### 3.2 Fuel and engine measurements

| Source field | Proposed clean name | Meaning | Units | Null % |
| :--- | :--- | :--- | :--- | ---: |
| `FQtyL` | `fuel_quantity_left` | Left fuel quantity | U | 0.0173% |
| `FQtyR` | `fuel_quantity_right` | Right fuel quantity | U | 0.0154% |
| `E1 FFlow` | `engine_fuel_flow` | Engine fuel-flow rate | U | 0.0172% |
| `E1 OilT` | `engine_oil_temperature` | Engine oil temperature | U | 0.0182% |
| `E1 OilP` | `engine_oil_pressure` | Engine oil pressure | U | 0.0205% |
| `E1 RPM` | `engine_speed_rpm` | Engine rotational speed | Revolutions/minute | 0.0188% |

### 3.3 Cylinder-head temperatures

| Source field | Proposed clean name | Meaning | Units | Null % |
| :--- | :--- | :--- | :--- | ---: |
| `E1 CHT1` | `cylinder_head_temperature_1` | Cylinder 1 head temperature | U | 0.5289% |
| `E1 CHT2` | `cylinder_head_temperature_2` | Cylinder 2 head temperature | U | 4.9251% |
| `E1 CHT3` | `cylinder_head_temperature_3` | Cylinder 3 head temperature | U | 4.9158% |
| `E1 CHT4` | `cylinder_head_temperature_4` | Cylinder 4 head temperature | U | 4.9131% |

### 3.4 Exhaust-gas temperatures

| Source field | Proposed clean name | Meaning | Units | Null % |
| :--- | :--- | :--- | :--- | ---: |
| `E1 EGT1` | `exhaust_gas_temperature_1` | Cylinder/channel 1 exhaust temperature | U | 0.0458% |
| `E1 EGT2` | `exhaust_gas_temperature_2` | Cylinder/channel 2 exhaust temperature | U | 0.0600% |
| `E1 EGT3` | `exhaust_gas_temperature_3` | Cylinder/channel 3 exhaust temperature | U | 0.0467% |
| `E1 EGT4` | `exhaust_gas_temperature_4` | Cylinder/channel 4 exhaust temperature | U | 0.0305% |

### 3.5 Flight and environmental measurements

| Source field | Proposed clean name | Meaning | Units | Null % |
| :--- | :--- | :--- | :--- | ---: |
| `OAT` | `outside_air_temperature` | Outside-air temperature | U | 0.0570% |
| `IAS` | `indicated_airspeed` | Indicated airspeed | U | 0.0474% |
| `VSpd` | `vertical_speed` | Vertical speed | U | 0.0507% |
| `NormAc` | `normal_acceleration` | Normal acceleration | U | 0.4031% |
| `AltMSL` | `altitude_msl` | Sea-level-referenced altitude | U | 0.4472% |

**Altitude caution:** Table 1's wording is not sufficient to verify the stored altitude unit. Do not label this field as feet, meters, or miles without resolving that ambiguity.

## 4. Sensor identifiers and annotation

These are **not additional measured sensor channels**.

| Source field | Proposed clean name | Observed type | Meaning / role | Stored null % |
| :--- | :--- | :--- | :--- | ---: |
| `Master Index` | `flight_index` | `int64` | Links to the header index; grouping key, not a predictor | 0.0000% |
| `timestep` | `timestep_index` | `int64` | Within-flight ordering field; sort before sequence analysis | 0.0000% |
| `cluster` | `maintenance_issue_code` | `string` | Coded maintenance-issue category corresponding one-to-one with header `label`; not an aircraft or event ID | 0.0000% |

**Evidence:** Schema and null percentages: [L2, L4](#7-evidence-and-verification). Index relationship and timestep ordering: [repository documentation][R] and [saved notebook][N].

### Verified maintenance-code mapping

The full local source was checked across **401 files and 112,239,320 sensor rows**. Joining distinct `(Master Index, cluster)` pairs to the header produced **28,935 matching associations**, with no unmatched indices and no association containing multiple codes. There are **36 codes and 36 readable labels**; each code maps to exactly one label and each label to exactly one code. This establishes the mapping in this release, not the authors' original code-assignment procedure. [L5](#7-evidence-and-verification)

For example, **`c_28` corresponds to `intake gasket leak/damage`**. `cluster` and `label` encode the same maintenance-category information; `before_after` is a separate timing category. Keep the code as annotation or a separately defined classification target, not a sensor predictor for that issue. It must not be used to establish aircraft identity or independent maintenance events.

The reported sampling cadence is one second, but `timestep` is an ordering field, not a calendar timestamp. Verify duplicates, gaps, and interval interpretation before converting steps into elapsed time. [Paper][P]

## 5. Analysis and modeling rules

These are project safeguards, not additional claims about source-field definitions.

### Use fields according to their roles

| Role | Fields / rule |
| :--- | :--- |
| Candidate measurements | The 23 channels in Section 3, after quality checks |
| Possible classification target | `before_after`; decide explicitly how to handle `same` |
| Sequence ordering | `timestep`; verify and sort complete flights |
| Joining / grouping | `Master Index`; preserve all rows belonging to an association together |
| Excluded sensor-model predictors | `before_after`, `date_diff`, `label`, `hierarchy`, `number_flights_before`, `cluster`, identifiers |
| Initially QA only | `flight_length`; validate semantics and consider recording-length bias |

### Preserve the real-data constraint

- Do not invent replacement readings, missing timesteps, aircraft IDs, maintenance dates, costs, labor, or business KPIs.
- Preserve missing readings. Document any later exclusion, transformation, scaling, or aggregation.
- A derived statistic is a calculation from observations, not a new measured sensor or an invented business fact.
- Missing metadata must not be interpreted as a maintenance category without evidence.

### Protect the validity of conclusions

- A before/after classifier studies retrospective label associations; it does not automatically prove future failure prediction or a causal maintenance effect.
- Keep complete flight associations together in training/test splits. Check whether different associations duplicate a physical flight before treating the groups as independent.
- Do not use `cluster` as an aircraft/event grouping key: the verified mapping identifies a maintenance-issue category, not an individual aircraft or event.
- Sensor differences may reflect operating conditions. Consider RPM, airspeed, outside temperature, and recording length when comparing groups.
- For forecasting, create targets within each flight and in timestep order. No future readings or post-flight metadata may leak into earlier predictions.
- Do not derive fleet-wide failure rates, readiness, or maintenance-event counts by simply counting these selected flight associations.

## 6. Open questions

The dictionary is populated, but the source does not establish every interpretation. Keep these tasks visible rather than filling gaps with assumptions.

| Status | Question / next check | Consequence until resolved |
| :--- | :--- | :--- |
| Open | Verify stored units/scales for fields marked U | Do not add unit-specific axis labels or thresholds |
| Open | Establish `date_diff` calculation and reference boundary | Retain source values; no day-based derivation yet |
| Open | Compare `flight_length` against complete sequence counts and source logic | No automatic duration conversion |
| Open | Verify `same` timing boundaries | Preserve as its own category |
| Open | Explain `number_flights_before` and `-1` | No early-warning lead-flight interpretation yet |
| Verified locally | `cluster` maps one-to-one to maintenance `label` across the full source | Maintenance-category annotation/target only; not an aircraft/event key or sensor predictor |
| Open | Explain missing `hierarchy` values | Do not map them to `other` |
| Open | Verify timestep gaps, duplicates, and ordering | No assumption of continuous elapsed time |
| Open | Check sensor NaNs/sentinels, ranges, join coverage, and physical-flight duplication | Metadata null counts are not a complete quality audit |
| Verified | Header index is unique and nonmissing | This check does not prove physical-flight uniqueness |
| Verified | Stored sensor null rates available for every field | Full-file Parquet metadata checked; no imputation performed |

## 7. Evidence and verification

### Local evidence

| ID | Evidence | Scope |
| :--- | :--- | :--- |
| L1 | `reports/inspection/header_types.csv`, `header_missing.csv`, `label_counts.csv` | Metadata column types, missing fractions, and maintenance-relation counts |
| L2 | `reports/inspection/sensor_types.csv` | Sensor-table column names and pandas/Dask types |
| L3 | `reports/inspection/header_preview.csv` | Examples only; not the basis of full-dataset percentages |
| L4 | Read-only verification of the source header and all 401 local Parquet file footers, October 30, 2026 | Header size, index, category counts, ranges; Parquet schema, row totals, and complete per-column stored null statistics |
| L5 | Read-only scan of `Master Index` and `cluster` from all 401 source Parquet files, joined to header `label`, October 30, 2026 | 28,935 matched associations; 36 codes and 36 labels; one-to-one mapping in both directions; no unmatched indices or multiple-code associations |

The existing inspection reports were not rewritten. L4 results are recorded in this document; no separate profiling script or report was added. Sensor rows were not loaded as one dataframe. Raw files and project scripts were not modified.

### Limits of the review

Parquet footer counts measure stored rows and nulls. They do not establish physical-flight uniqueness, complete header/sensor joins, correct physical units, sensor validity, or the absence of other missing-value encodings. Those remain quality checks for later phases.

### Source references

- [Authors' repository: table linkage and ordering guidance][R]
- [Authors' saved full-data example notebook][N]
- [Dataset paper: sensor meanings and maintenance context][P]
- [Zenodo data release][Z]

### Viewing this document

In VS Code, open this Markdown file and press **Ctrl+Shift+V** for the formatted preview. Use **Ctrl+K**, then **V** to open the preview beside the editable text. No Markdown extension is required. [VS Code Markdown documentation][V]

[R]: https://github.com/hyang0129/NGAFIDDATASET
[N]: https://github.com/hyang0129/NGAFIDDATASET/blob/main/NGAFID_DATASET_DASK_EXAMPLE.ipynb
[P]: https://arxiv.org/html/2210.07317
[Z]: https://zenodo.org/records/6624956
[V]: https://code.visualstudio.com/docs/languages/markdown
