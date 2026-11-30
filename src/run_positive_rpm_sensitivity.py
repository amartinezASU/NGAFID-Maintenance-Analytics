"""Paired positive-RPM sensitivity analysis using frozen development CV folds.

Original full-cohort out-of-fold predictions are reused, not refitted. They
are scored on the SAME positive-RPM validation IDs as newly fitted models
whose training rows are restricted to positive RPM. No holdout is scored.
"""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning

import run_focused_baseline as baseline

DATA = baseline.DATA
REFERENCE = baseline.OUTPUT
OUTPUT = baseline.ROOT / "reports/positive_rpm_sensitivity_development_v1"
REFERENCE_FILES = ["development_oof_predictions.csv", "fold_metrics.csv", "cv_summary.csv", "run_metadata.json"]
MODEL_NAMES = {"majority_class", "logistic_regression"}
ORIGINAL = "original_full_training"
RESTRICTED = "positive_rpm_only_training"


def hashes(data_folder=DATA, reference_folder=REFERENCE):
    result = {"data/" + name: value for name, value in baseline.input_hashes(data_folder).items()}
    result.update({"reference/" + name: hashlib.sha256((reference_folder / name).read_bytes()).hexdigest() for name in REFERENCE_FILES})
    return result


def check_predictions(development, predictions, n_splits):
    required = {"flight_id", "maintenance_label", "partition", "fold", "model", "actual_pre_maintenance", "predicted_pre_maintenance"}
    if set(predictions.columns) != required or predictions.isna().any().any():
        raise ValueError("Unexpected or missing reference-prediction fields.")
    if set(predictions.model) != MODEL_NAMES or set(predictions.partition) != {"development"}:
        raise ValueError("Reference predictions must contain only development records and the two baseline models.")
    if predictions.duplicated(["flight_id", "model"]).any() or len(predictions) != 2 * len(development):
        raise ValueError("Each development ID needs exactly one reference prediction per model.")
    if set(predictions.flight_id) != set(development.flight_id):
        raise ValueError("Reference predictions and eligible development IDs differ.")
    for name in ["actual_pre_maintenance", "predicted_pre_maintenance"]:
        if not predictions[name].isin([0, 1]).all():
            raise ValueError("Predicted and actual labels must be 0 or 1.")
    if not pd.api.types.is_integer_dtype(predictions.fold) or not predictions.fold.between(1, n_splits).all():
        raise ValueError("Invalid saved fold numbers.")
    lookup = development.set_index("flight_id")
    if not predictions.actual_pre_maintenance.eq(predictions.flight_id.map(lookup.target_pre_maintenance)).all():
        raise ValueError("Reference targets disagree with prepared development data.")
    if not predictions.maintenance_label.eq(predictions.flight_id.map(lookup.maintenance_label)).all():
        raise ValueError("Reference maintenance categories disagree with prepared data.")
    if not predictions.groupby("flight_id").fold.nunique().eq(1).all():
        raise ValueError("The baseline models do not share the same saved folds.")
    assignments = predictions[["flight_id", "fold"]].drop_duplicates()
    if "fold" in development:
        if not assignments.fold.eq(assignments.flight_id.map(lookup.fold)).all():
            raise ValueError("A development fold assignment changed.")
    else:
        development = development.merge(assignments, on="flight_id", validate="one_to_one")
    return development.sort_values("flight_id").reset_index(drop=True)


def check_support(development, n_splits):
    baseline.check_cv_support(development, n_splits)
    flag = "positive_rpm_sensitivity_eligible"
    if not pd.api.types.is_bool_dtype(development[flag]) or development[flag].isna().any():
        raise ValueError("Positive-RPM flags must be nonmissing booleans.")
    if not pd.api.types.is_integer_dtype(development.fold):
        raise ValueError("Fold assignments must be saved integer IDs.")
    for category in baseline.CATEGORIES:
        group = development[development.maintenance_label.eq(category)]
        if set(group.fold) != set(range(1, n_splits + 1)):
            raise ValueError("Expected all saved folds within each category.")
        for fold in range(1, n_splits + 1):
            training = group[group.fold.ne(fold) & group[flag]]
            validation = group[group.fold.eq(fold) & group[flag]]
            if set(training.target_pre_maintenance) != {0, 1} or set(validation.target_pre_maintenance) != {0, 1}:
                raise ValueError(
                    f"Insufficient positive-RPM class support: {category}, fold {fold}. "
                    "Do not reroll folds; review the unsupported comparison."
                )


def check_reference_metrics(development, predictions, folds, summary, n_splits):
    if len(folds) != len(baseline.CATEGORIES) * len(MODEL_NAMES) * n_splits or len(summary) != len(baseline.CATEGORIES) * len(MODEL_NAMES):
        raise ValueError("Unexpected reference report row counts.")
    if folds.duplicated(["maintenance_label", "model", "fold"]).any() or summary.duplicated(["maintenance_label", "model"]).any():
        raise ValueError("Duplicate reference metric keys.")
    for _, row in folds.iterrows():
        group = predictions[predictions.maintenance_label.eq(row.maintenance_label) & predictions.model.eq(row.model) & predictions.fold.eq(row.fold)]
        available = development.maintenance_label.eq(row.maintenance_label).sum()
        if len(group) != row.validation_associations or available - len(group) != row.training_associations:
            raise ValueError("Reference training/validation counts do not reconcile.")
        for metric, expected in baseline.scores(group.actual_pre_maintenance, group.predicted_pre_maintenance).items():
            if not np.isclose(row[metric], expected, rtol=0, atol=1e-12):
                raise ValueError("Reference fold metrics disagree with saved predictions.")
    for _, row in summary.iterrows():
        group = predictions[predictions.maintenance_label.eq(row.maintenance_label) & predictions.model.eq(row.model)]
        if len(group) != row.development_associations:
            raise ValueError("Reference summary population does not reconcile.")
        for metric, expected in baseline.scores(group.actual_pre_maintenance, group.predicted_pre_maintenance).items():
            if not np.isclose(row["oof_" + metric], expected, rtol=0, atol=1e-12):
                raise ValueError("Reference summary metrics disagree with saved predictions.")
        selected = folds[folds.maintenance_label.eq(row.maintenance_label) & folds.model.eq(row.model)]
        if not np.isclose(selected.macro_f1.mean(), row.cv_macro_f1_mean) or not np.isclose(selected.macro_f1.std(ddof=1), row.cv_macro_f1_sd):
            raise ValueError("Reference fold means/standard deviations do not reconcile.")


def load_inputs(data_folder=DATA, reference_folder=REFERENCE):
    metadata = json.loads((reference_folder / "run_metadata.json").read_text(encoding="utf-8"))
    if metadata["input_sha256"] != baseline.input_hashes(data_folder):
        raise ValueError("Prepared inputs changed since the baseline run.")
    if metadata["predictors"] != baseline.BASELINE_FEATURES or metadata["models"] != {name: repr(model) for name, model in baseline.make_models().items()}:
        raise ValueError("Model definitions or predictors changed since the baseline.")
    current_versions = {"scikit_learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__}
    if metadata["versions"] != current_versions:
        raise ValueError("Runtime versions differ from the reference; review before comparing.")
    if metadata["holdout_scored"] is not False or metadata["counts"]["holdout_rows_fitted_or_scored"] != 0:
        raise ValueError("Reference run was not development-only.")
    n_splits = metadata["folds"]
    if not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("Invalid frozen fold count.")
    development, counts = baseline.load_development(data_folder)
    flag = "positive_rpm_sensitivity_eligible"
    flags = pd.read_csv(data_folder / "associations_wide.csv", usecols=["flight_id", flag, "E1 RPM__max", "eligible__E1 RPM__mean"])
    if flags.flight_id.duplicated().any() or flags[flag].isna().any() or not pd.api.types.is_bool_dtype(flags[flag]):
        raise ValueError("Invalid sensitivity flags or duplicate IDs.")
    expected = flags["eligible__E1 RPM__mean"] & np.isfinite(flags["E1 RPM__max"]) & flags["E1 RPM__max"].gt(0)
    if not flags[flag].eq(expected).all():
        raise ValueError("Sensitivity flag disagrees with the predeclared positive-RPM rule.")
    development = development.merge(flags[["flight_id", flag]], on="flight_id", validate="one_to_one", how="left")
    predictions = pd.read_csv(reference_folder / "development_oof_predictions.csv")
    development = check_predictions(development, predictions, n_splits)
    check_support(development, n_splits)
    check_reference_metrics(development, predictions, pd.read_csv(reference_folder / "fold_metrics.csv"), pd.read_csv(reference_folder / "cv_summary.csv"), n_splits)
    cohort = development.groupby(["maintenance_label", "before_after"]).agg(
        baseline_development_associations=("flight_id", "size"), positive_rpm_associations=(flag, "sum")
    ).reset_index()
    cohort["not_in_positive_rpm_sensitivity"] = cohort.baseline_development_associations - cohort.positive_rpm_associations
    counts["positive_rpm_development_eligible"] = int(development[flag].sum())
    counts["not_in_positive_rpm_sensitivity"] = int((~development[flag]).sum())
    return development, predictions, cohort, counts, n_splits


def run_comparison(development, original_predictions, n_splits, progress=False):
    development = check_predictions(development, original_predictions, n_splits)
    check_support(development, n_splits)
    fold_rows, prediction_rows = [], []
    flag = "positive_rpm_sensitivity_eligible"
    for category in baseline.CATEGORIES:
        group = development[development.maintenance_label.eq(category)].sort_values("flight_id").set_index("flight_id")
        for fold in range(1, n_splits + 1):
            original_training = group[group.fold.ne(fold)]
            training = original_training[original_training[flag]]
            validation = group[group.fold.eq(fold) & group[flag]]
            if set(training.index) & set(validation.index):
                raise AssertionError("Positive training and validation IDs overlap.")
            for name, estimator in baseline.make_models().items():
                saved = original_predictions[original_predictions.maintenance_label.eq(category) & original_predictions.model.eq(name)].set_index("flight_id")
                old = saved.loc[validation.index, "predicted_pre_maintenance"].to_numpy()
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    estimator.fit(training[baseline.BASELINE_FEATURES], training.target_pre_maintenance.astype(int))
                new = estimator.predict(validation[baseline.BASELINE_FEATURES]).astype(int)
                for strategy, guesses, training_count in [(ORIGINAL, old, len(original_training)), (RESTRICTED, new, len(training))]:
                    fold_rows.append({
                        "maintenance_label": category, "model": name, "training_strategy": strategy, "fold": fold,
                        "training_associations": training_count, "positive_validation_associations": len(validation),
                        **baseline.scores(validation.target_pre_maintenance, guesses),
                    })
                    for flight_id, actual, predicted in zip(validation.index, validation.target_pre_maintenance, guesses):
                        prediction_rows.append({
                            "flight_id": int(flight_id), "maintenance_label": category, "partition": "development",
                            "fold": fold, "model": name, "training_strategy": strategy,
                            "actual_pre_maintenance": int(actual), "predicted_pre_maintenance": int(predicted),
                        })
            if progress:
                print(f"Completed {category}: saved fold {fold}/{n_splits}", flush=True)
    folds = pd.DataFrame(fold_rows)
    predictions = pd.DataFrame(prediction_rows).sort_values(["maintenance_label", "model", "training_strategy", "flight_id"]).reset_index(drop=True)
    expected_ids = set(development.loc[development[flag], "flight_id"])
    if set(predictions.flight_id) != expected_ids or len(predictions) != len(expected_ids) * 4:
        raise AssertionError("Paired positive-validation coverage failed.")
    if predictions.duplicated(["flight_id", "model", "training_strategy"]).any() or not predictions.groupby("flight_id").fold.nunique().eq(1).all():
        raise AssertionError("Duplicate predictions or inconsistent paired fold assignments.")
    comparisons = []
    for category in baseline.CATEGORIES:
        available = development[development.maintenance_label.eq(category)]
        positive = available[available[flag]]
        for name in sorted(MODEL_NAMES):
            selected = predictions[predictions.maintenance_label.eq(category) & predictions.model.eq(name)]
            old = selected[selected.training_strategy.eq(ORIGINAL)].sort_values("flight_id")
            new = selected[selected.training_strategy.eq(RESTRICTED)].sort_values("flight_id")
            if not old.flight_id.tolist() == new.flight_id.tolist() or not old.actual_pre_maintenance.tolist() == new.actual_pre_maintenance.tolist():
                raise AssertionError("The two strategies are not scored on identical validation IDs/targets.")
            per_fold = folds[folds.maintenance_label.eq(category) & folds.model.eq(name)].pivot(index="fold", columns="training_strategy", values="macro_f1")
            row = {
                "maintenance_label": category, "model": name,
                "evaluation_population": "positive_rpm_development_associations_only",
                "positive_validation_associations": len(positive),
                "positive_before_associations": int(positive.target_pre_maintenance.eq(1).sum()),
                "positive_after_associations": int(positive.target_pre_maintenance.eq(0).sum()),
                "original_available_training_population": len(available),
                "positive_available_training_population": len(positive),
                "original_training_cv_macro_f1_mean": float(per_fold[ORIGINAL].mean()),
                "positive_training_cv_macro_f1_mean": float(per_fold[RESTRICTED].mean()),
                "paired_cv_macro_f1_change": float((per_fold[RESTRICTED] - per_fold[ORIGINAL]).mean()),
                "original_training_cv_macro_f1_sd": float(per_fold[ORIGINAL].std(ddof=1)),
                "positive_training_cv_macro_f1_sd": float(per_fold[RESTRICTED].std(ddof=1)),
            }
            for prefix, predictions_for_strategy in [("original_training_oof_", old), ("positive_training_oof_", new)]:
                row.update({prefix + metric: value for metric, value in baseline.scores(predictions_for_strategy.actual_pre_maintenance, predictions_for_strategy.predicted_pre_maintenance).items()})
            comparisons.append(row)
    return folds, pd.DataFrame(comparisons), predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true", help="Check data, saved predictions and paired-fold support; no fitting or reports.")
    args = parser.parse_args()
    if not args.validate_only and OUTPUT.exists():
        raise FileExistsError("Sensitivity results already exist; nothing was fitted or overwritten.")
    original_hashes = hashes(DATA, REFERENCE)
    development, original_predictions, cohort, counts, n_splits = load_inputs(DATA, REFERENCE)
    print("Saved inputs, reference metrics and paired-fold support checks passed.")
    print(cohort.to_string(index=False))
    print(json.dumps(counts, indent=2))
    if args.validate_only:
        print("Validation only: no models fitted, no new predictions or reports created.")
        return
    folds, comparison, predictions = run_comparison(development, original_predictions, n_splits, progress=True)
    if hashes(DATA, REFERENCE) != original_hashes:
        raise ValueError("An input/reference changed during the run; results were not saved.")
    OUTPUT.mkdir(parents=False, exist_ok=False)
    comparison.to_csv(OUTPUT / "positive_rpm_comparison.csv", index=False, mode="x")
    folds.to_csv(OUTPUT / "paired_fold_metrics.csv", index=False, mode="x")
    predictions.to_csv(OUTPUT / "positive_rpm_oof_predictions.csv", index=False, mode="x")
    cohort.to_csv(OUTPUT / "cohort_counts.csv", index=False, mode="x")
    metadata = {
        "scope": "Same positive-RPM validation IDs and frozen folds; original full-training predictions versus positive-only training.",
        "input_sha256": original_hashes, "counts": counts, "folds": n_splits,
        "predictors": baseline.BASELINE_FEATURES,
        "models": {name: repr(model) for name, model in baseline.make_models().items()},
        "new_cv_estimators_fitted": len(baseline.CATEGORIES) * n_splits * len(MODEL_NAMES),
        "original_predictions_reused": True, "folds_reassigned": False,
        "holdout_scored": False, "balancing": False, "imputation": False, "hyperparameter_tuning": False,
        "versions": {"scikit_learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "limitations": [
            "Both columns score the same positive-RPM validation population; do not directly compare their numbers with full-population CV scores as if populations were identical.",
            "Changed training size and composition can both affect results. This is not a causal test of the role of zero RPM.",
            "Positive maximum RPM means some recorded positive RPM, not verified airborne operation or a healthy aircraft.",
            "Association-level dependence, prior full-source EDA, and unadjusted recording-length/operating context remain limitations.",
            "Paired fold deltas and standard deviations are descriptive, not significance tests or confidence intervals.",
        ],
    }
    with (OUTPUT / "run_metadata.json").open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print("\nPaired positive-RPM development comparison completed. Holdout was not fitted or scored.")
    print(comparison[["maintenance_label", "model", "positive_validation_associations", "original_training_cv_macro_f1_mean", "positive_training_cv_macro_f1_mean", "paired_cv_macro_f1_change"]].round(4).to_string(index=False))
    print("Saved:", OUTPUT)
    print("Source data, prepared tables, frozen splits and original baseline results were not changed.")


if __name__ == "__main__":
    main()
