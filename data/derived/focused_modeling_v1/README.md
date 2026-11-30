# Focused modeling preparation v1

This is an exploratory before-versus-after maintenance study of the three approved categories.
The master table preserves all associations, all 92 saved values, missing values, and per-feature eligibility flags.
No source records were overwritten. No values were filled, no balancing was performed, and no model was fitted.

## Using the data

1. Join associations_wide.csv to split_manifest.csv by flight_id with a one-to-one check.
2. Work separately within each maintenance_label for the initial models.
3. For the 16-feature baseline, require baseline_core16_eligible == True.
4. Select predictor columns ONLY from baseline_predictor_allowlist in preparation_summary.json.
   Never automatically use every numeric column. IDs, timing labels, target, category,
   recording bands, quality flags and counts are not baseline sensor predictors.
5. Fit preprocessing and tune models using development records only, within training folds.
   Reserve holdout outcomes until model/feature rules are fixed. Do not repeatedly try seeds.
6. Reuse the same manifest for positive-RPM, balanced-training, context and temporal comparisons.
   Positive RPM is a sensitivity filter, not proof of airborne operation. Do not rebalance holdout records.
7. Additional sensor models must apply their own eligibility masks. Compare competing feature
   sets on common eligible evaluation associations and report the associated attrition.

The split is approximately 80/20 within each category/timing stratum, with holdout counts rounded up.
It was assigned to all candidates before applying baseline eligibility, using seeded SHA256 ID ranks.
The exact saved manifest is authoritative; ID ranking is not a chronological interpretation of IDs.

## Limits

The source lacks verified aircraft/event grouping and chronology. This split does not prove independence.
The earlier raw-source audit found no identical complete recordings, but partial overlaps and related
aircraft/events remain unresolved. Prior EDA used the full source, so later results remain exploratory.
Recording-row bands are not verified airborne-duration bands. Post-maintenance is not a healthy label.

The two baseline exclusions remain in the master table and split manifest with their failed-feature reasons.
All 36 categories remain available in the original full-source exploratory analysis.
