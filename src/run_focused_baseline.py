"""Development-only cross-validation of the predeclared 16-feature baseline.

Use --validate-only for input checks without fitting or creating reports.
No holdout scoring, tuning, resampling, imputation, final-model fitting or
PostgreSQL access is implemented in this script.
"""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from prepare_focused_modeling import BASELINE_FEATURES, CATEGORIES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/derived/focused_modeling_v1"
OUTPUT = ROOT / "reports/focused_baseline_development_v1"
SEED = 42
N_SPLITS = 5
INPUT_NAMES = ["associations_wide.csv", "split_manifest.csv", "preparation_summary.json"]


def input_hashes(folder):
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in INPUT_NAMES}


def load_development(folder=DATA):
    configuration = json.loads((folder / "preparation_summary.json").read_text(encoding="utf-8"))
    if configuration["baseline_predictor_allowlist"] != BASELINE_FEATURES:
        raise ValueError("The baseline must use exactly the 16 predeclared sensor features.")
    if configuration["target"] != {"column": "target_pre_maintenance", "before": 1, "after": 0}:
        raise ValueError("Unexpected target definition.")
    metadata = ["flight_id", "maintenance_label", "before_after", "target_pre_maintenance", "baseline_core16_eligible"]
    flag_columns = ["eligible__" + feature for feature in BASELINE_FEATURES]
    # Do not load unrelated numeric columns as possible predictors.
    wide = pd.read_csv(folder / "associations_wide.csv", usecols=metadata + BASELINE_FEATURES + flag_columns)
    manifest = pd.read_csv(folder / "split_manifest.csv")
    if set(manifest.columns) != {"flight_id", "maintenance_label", "before_after", "partition"}:
        raise ValueError("Unexpected split manifest columns.")
    if wide.flight_id.isna().any() or manifest.flight_id.isna().any() or wide.flight_id.duplicated().any() or manifest.flight_id.duplicated().any():
        raise ValueError("Association IDs must be present and unique in both files.")
    if set(wide.flight_id) != set(manifest.flight_id) or len(wide) != configuration["associations"]:
        raise ValueError("Wide table and frozen manifest IDs/counts disagree.")
    if wide[metadata].isna().any().any() or not wide.before_after.isin(["before", "after"]).all():
        raise ValueError("Missing metadata or invalid maintenance timing.")
    if set(wide.maintenance_label) != set(CATEGORIES):
        raise ValueError("Unexpected maintenance categories.")
    if not wide.target_pre_maintenance.eq(wide.before_after.eq("before").astype(int)).all():
        raise ValueError("Target must equal 1 before and 0 after maintenance.")
    for column in ["baseline_core16_eligible"] + flag_columns:
        if not pd.api.types.is_bool_dtype(wide[column]) or wide[column].isna().any():
            raise ValueError(f"Expected nonmissing boolean quality flag: {column}")
    usable = wide[flag_columns].all(axis=1) & np.isfinite(wide[BASELINE_FEATURES]).all(axis=1)
    if not usable.eq(wide.baseline_core16_eligible).all():
        raise ValueError("Baseline eligibility does not match its 16 features.")
    joined = wide.merge(manifest, on="flight_id", validate="one_to_one", suffixes=("", "_manifest"))
    if not joined.maintenance_label.eq(joined.maintenance_label_manifest).all() or not joined.before_after.eq(joined.before_after_manifest).all():
        raise ValueError("Metadata changed relative to the frozen split.")
    if not joined.partition.isin(["development", "holdout"]).all():
        raise ValueError("Invalid or missing partition assignment.")
    actual = joined.groupby(["maintenance_label", "partition", "before_after"]).agg(
        candidate_associations=("flight_id", "size"), baseline_eligible=("baseline_core16_eligible", "sum")
    ).sort_index()
    expected = pd.DataFrame(configuration["category_partition_timing_counts"]).set_index(
        ["maintenance_label", "partition", "before_after"]
    )[["candidate_associations", "baseline_eligible"]].sort_index()
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
    # The returned frame contains development records ONLY, never holdout rows.
    development = joined.loc[joined.partition.eq("development") & joined.baseline_core16_eligible,
        metadata + ["partition"] + BASELINE_FEATURES].sort_values("flight_id").reset_index(drop=True)
    counts = {
        "development_candidates": int(joined.partition.eq("development").sum()),
        "development_eligible": len(development),
        "holdout_candidates_reserved": int(joined.partition.eq("holdout").sum()),
        "holdout_eligible_reserved": int((joined.partition.eq("holdout") & joined.baseline_core16_eligible).sum()),
        "holdout_rows_fitted_or_scored": 0,
    }
    return development, counts


def check_cv_support(development, n_splits=N_SPLITS):
    if n_splits < 2 or development.empty or not development.partition.eq("development").all():
        raise ValueError("CV requires at least two folds and development-only data.")
    if development.flight_id.duplicated().any() or set(development.maintenance_label) != set(CATEGORIES):
        raise ValueError("CV requires unique association IDs and all three categories.")
    if not development.before_after.isin(["before", "after"]).all():
        raise ValueError("CV accepts only before/after timing labels.")
    if not development.baseline_core16_eligible.all() or not np.isfinite(development[BASELINE_FEATURES]).all().all():
        raise ValueError("CV input contains ineligible or nonfinite baseline values.")
    if not development.target_pre_maintenance.eq(development.before_after.eq("before").astype(int)).all():
        raise ValueError("CV target/timing mismatch.")
    counts = development.groupby(["maintenance_label", "target_pre_maintenance"]).size().unstack(fill_value=0)
    if set(counts.columns) != {0, 1} or counts.min().min() < n_splits:
        raise ValueError("Each category/class needs at least one record per CV fold.")


def make_models():
    return {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000, tol=1e-4, class_weight=None)),
        ]),
    }


def scores(actual, predicted):
    precision, recall, f1, _ = precision_recall_fscore_support(actual, predicted, labels=[0, 1], zero_division=0)
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    return {
        "macro_f1": float(np.mean(f1)), "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "after_precision": float(precision[0]), "after_recall": float(recall[0]), "after_f1": float(f1[0]),
        "before_precision": float(precision[1]), "before_recall": float(recall[1]), "before_f1": float(f1[1]),
        "actual_after_predicted_after": int(matrix[0, 0]), "actual_after_predicted_before": int(matrix[0, 1]),
        "actual_before_predicted_after": int(matrix[1, 0]), "actual_before_predicted_before": int(matrix[1, 1]),
    }


def run_cv(development, n_splits=N_SPLITS, seed=SEED, progress=False):
    check_cv_support(development, n_splits)
    fold_rows, prediction_rows = [], []
    for category in CATEGORIES:
        group = development.loc[development.maintenance_label.eq(category)].sort_values("flight_id").set_index("flight_id")
        x = group[BASELINE_FEATURES]  # Explicit allowlist: never select all numeric columns.
        y = group.target_pre_maintenance.astype(int)
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold, (training, validation) in enumerate(splitter.split(x, y), 1):
            if set(x.iloc[training].index) & set(x.iloc[validation].index):
                raise AssertionError("Training/validation IDs overlap.")
            # Both models receive exactly the same training and validation IDs.
            for name, estimator in make_models().items():
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    estimator.fit(x.iloc[training], y.iloc[training])
                predicted = estimator.predict(x.iloc[validation]).astype(int)
                fold_rows.append({
                    "maintenance_label": category, "model": name, "fold": fold,
                    "training_associations": len(training), "validation_associations": len(validation),
                    **scores(y.iloc[validation], predicted),
                })
                for flight_id, actual, guess in zip(x.iloc[validation].index, y.iloc[validation], predicted):
                    prediction_rows.append({
                        "flight_id": int(flight_id), "maintenance_label": category, "partition": "development",
                        "fold": fold, "model": name, "actual_pre_maintenance": int(actual), "predicted_pre_maintenance": int(guess),
                    })
            if progress:
                print(f"Completed {category}: development fold {fold}/{n_splits}", flush=True)
    folds = pd.DataFrame(fold_rows)
    predictions = pd.DataFrame(prediction_rows).sort_values(["maintenance_label", "model", "flight_id"]).reset_index(drop=True)
    if predictions.duplicated(["flight_id", "model"]).any() or len(predictions) != len(development) * 2:
        raise AssertionError("Each development association must have one out-of-fold prediction per model.")
    if set(predictions.flight_id) != set(development.flight_id) or not predictions.groupby("flight_id").fold.nunique().eq(1).all():
        raise AssertionError("Out-of-fold coverage or paired fold assignment failed.")
    summaries = []
    for (category, name), group in predictions.groupby(["maintenance_label", "model"], sort=True):
        selected = folds.loc[folds.maintenance_label.eq(category) & folds.model.eq(name)]
        summaries.append({
            "maintenance_label": category, "model": name, "development_associations": len(group),
            "after_associations": int(group.actual_pre_maintenance.eq(0).sum()),
            "before_associations": int(group.actual_pre_maintenance.eq(1).sum()),
            "cv_macro_f1_mean": float(selected.macro_f1.mean()),
            "cv_macro_f1_sd": float(selected.macro_f1.std(ddof=1)),
            **{"oof_" + key: value for key, value in scores(group.actual_pre_maintenance, group.predicted_pre_maintenance).items()},
        })
    return folds, pd.DataFrame(summaries), predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true", help="Check files and CV support without fitting or writing reports.")
    args = parser.parse_args()
    if not args.validate_only and OUTPUT.exists():
        raise FileExistsError("Results already exist; review them before authorizing another run. Nothing was fitted or overwritten.")
    original_hashes = input_hashes(DATA)
    development, counts = load_development(DATA)
    check_cv_support(development)
    print("Input and development-only CV checks passed.")
    print(json.dumps(counts, indent=2))
    print(development.groupby(["maintenance_label", "before_after"]).size().unstack().to_string())
    if args.validate_only:
        print("Validation only: no models fitted, no predictions made, no reports written.")
        return
    folds, summary, predictions = run_cv(development, progress=True)
    if input_hashes(DATA) != original_hashes:
        raise ValueError("An input changed during fitting; results were not saved.")
    # All fitting succeeds before creating any persistent report files.
    OUTPUT.mkdir(parents=False, exist_ok=False)
    folds.to_csv(OUTPUT / "fold_metrics.csv", index=False, mode="x")
    summary.to_csv(OUTPUT / "cv_summary.csv", index=False, mode="x")
    predictions.to_csv(OUTPUT / "development_oof_predictions.csv", index=False, mode="x")
    metadata = {
        "scope": "Development-only, separate-category summary-sensor benchmark; not duration/context adjusted.",
        "input_sha256": original_hashes, "counts": counts, "predictors": BASELINE_FEATURES,
        "target": "1 before maintenance; 0 after maintenance", "seed": SEED, "folds": N_SPLITS,
        "models": {name: repr(estimator) for name, estimator in make_models().items()},
        "threshold": "Default classifier predict decision rule; no threshold tuning.",
        "cross_validation_estimators_fitted": len(folds), "final_models_fitted": 0,
        "imputation": False, "balancing": False, "hyperparameter_tuning": False,
        "holdout_scored": False,
        "versions": {"scikit_learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "limitations": [
            "Association-level CV does not establish aircraft/event independence or chronological generalization.",
            "Prior EDA used the full dataset; this is exploratory development evidence.",
            "Fold standard deviations are descriptive, not confidence intervals or significance tests.",
            "Pooled out-of-fold scores and mean fold scores are different summaries; neither scores a final single fitted model.",
            "Timing classification is not fault diagnosis, causation, or a healthy/unhealthy classification.",
        ],
    }
    with (OUTPUT / "run_metadata.json").open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print("\nDevelopment-only comparison completed. Holdout was not fitted or scored.")
    print(summary[["maintenance_label", "model", "development_associations", "cv_macro_f1_mean", "cv_macro_f1_sd", "oof_macro_f1", "oof_accuracy", "oof_before_recall", "oof_after_recall"]].round(4).to_string(index=False))
    print("Saved:", OUTPUT)
    print("Source data, prepared tables, split assignments and PostgreSQL were not changed.")


if __name__ == "__main__":
    main()
