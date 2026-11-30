NGAFID Maintenance Analytics completed final analysis
November 29, 2026

The final report is DAT490_NGAFID_Final_Report.pdf in the Capstone Project folder.
The original submitted DAT490 Capstone Rough Draft.pdf remains unchanged.

The original split manifest and model settings were frozen before final scoring.
The protocol is protocol.json. Evaluation was performed once with
src/run_final_analysis.py --evaluate after --prepare.

Original baseline continuity check
861 eligible development records were used for training and all 219 originally
reserved records were scored. This check does not use the later 300-row minimum.

Research question evaluation
711 development records met the 300-row minimum for RQ1. The extra temporal
quality rules left 710 for RQ2. Of the 219 reserved records, 183 passed the
300-row minimum; all 183 also passed the temporal and context rules.
There were 78 engine-failure, 86 cylinder-compression, and 19 oil-category
test records. Competing models used the same test IDs within each question.

The primary model selected before test scoring was pooled, category-specific
logistic regression using the 16 original summaries and the 300-row minimum.
Its test macro-F1 was 0.714950 for engine failure, 0.641409 for cylinder
compression, and 0.308123 for oil leak/pressure. The oil model performed worse
than the majority reference. No test-set winner was selected or retuned.

Saved outputs
model_summary.csv: all 21 model/category results, metrics, and confusion counts.
predictions.csv: association-level probabilities, predictions, and true labels.
cohort_counts.csv: before/after counts for all evaluation populations.
length_cutoffs.csv: development-derived final recording-length boundaries.
training_support.csv: model subgroup counts and hashed training/test ID lists.
temporal_test_features.csv and temporal_quality.csv: raw-derived temporal inputs.
rq2_test_exclusions.csv: empty because all 183 length-eligible records qualified.
subgroup_metrics.csv: final scores within each recording-length group.
selected_model_coefficients.csv: standardized coefficients for the primary model.
feature_descriptive_statistics.csv: all 32 focused variables by timing group.
report_snapshot.json: saved inputs to the final report and tables.
evaluation.json and independent_validation.json: input and metric verification.
figures/: final test plots, original EDA redraws, and variable diagnostics.

Quality review
All 21 saved result groups were independently checked against predictions.
Raw readings reconciled with all 16 summaries for every later test record.
Training and test IDs did not overlap. Original prepared inputs, split
assignments, rough draft, and development results matched protected hashes.
All 50 existing project tests passed.

The draft's planned equal-class training check was completed separately in
reports/balanced_training_development_final_v1. This was a retrospective
development-only sensitivity after final scoring. It changed no final model
or test prediction. Its training folds were downsampled to equal class sizes;
validation records kept their original class distribution.

Interpretation
Results classify source before/after timing labels. Unknown aircraft and
maintenance-event relationships limit independence. Earlier EDA reviewed the
full source. These are exploratory association-level results, not diagnostic
or airworthiness decisions. The reserved set has now been scored and should
not be reused as a fresh test set for tuning.
