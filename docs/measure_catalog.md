# Measure Catalog

## Current scope

- Dataset: NGAFID full-release data.
- Current analysis: 20-record technical pilot.
- Maintenance category: intake gasket leak/damage.
- Reporting source: mart.flight_feature_reporting.
- Each reporting row represents one feature for one flight association.
- These pilot results are not estimates for the aircraft fleet.

## M01 — Included flight associations

- Purpose: Describe the size of the current cohort.
- Formula: COUNT(DISTINCT flight_id).
- Unit: Flight associations.
- Current result: 20 total; 9 before, 6 after, and 5 same.
- Limitation: A flight association is not an aircraft or a verified
  independent maintenance event.

## M02 — Eligible feature records

- Purpose: Count feature records that pass the current quality policy.
- Formula: Count records where eligible_for_analysis is TRUE.
- Unit: Flight–feature records.
- Current result: 1,744 eligible out of 1,840 records.
- Quality rule: At least 90% finite sensor coverage and a defined,
  finite calculated feature value.
- Limitation: This is not the number of eligible flights. Eligibility
  depends on the feature being analyzed.

## M03 — Undefined feature values

- Purpose: Identify features that could not be calculated.
- Formula: Count records where value IS NULL.
- Unit: Flight–feature records.
- Current result: 80.
- Treatment: Retain NULL; do not replace it with zero.
- Limitation: NULL alone does not identify the underlying cause.

## M04 — Feature-specific analysis coverage

- Purpose: Show how much of a candidate cohort supports a selected feature.
- Formula: 100 × eligible flight associations / candidate flight associations.
- Unit: Percent.
- Scope: One selected feature and one explicitly defined cohort.
- Report alongside: Candidate, eligible, and excluded counts.
- Limitation: This is feature availability, not aircraft health.

## M05 — Median flight-level mean oil pressure

- Purpose: Summarize the typical flight-level average oil-pressure value.
- Selected feature: E1 OilP__mean.
- Formula: Median of eligible flight-level feature values within each group.
- Weighting: Each flight association contributes one value.
- Unit: Source measurement units; physical unit not yet verified.
- Exclusions: Ineligible or undefined selected-feature values.
- Pilot results:
  - After: 65.64928796617536; eligible count 6.
  - Before: 61.99115470852018; eligible count 9.
  - Same: 59.184202049780374; eligible count 5.
- Excluded pilot records for this feature: 0.
- Limitation: A descriptive association, not evidence that maintenance
  caused a change or that oil pressure diagnoses an intake-gasket fault.
- SQL reference: sql/003_pilot_oil_pressure_summary.sql.

## Planned before-versus-after research cohort

- Exclude same from this specific comparison, not from the preserved source.
- Define required features before applying cohort quality exclusions.
- Preserve all eligible records for the primary analysis.
- Consider a separate reproducible balanced subset.
- Final balancing scope and sampling rules remain to be confirmed.
- Equal group sizes do not establish matched aircraft or maintenance events.

## Not yet available

- Held-out model performance.
- Validated diagnostic thresholds.
- Full-dataset feature-quality results.
- Verified independent aircraft or maintenance-event groupings.