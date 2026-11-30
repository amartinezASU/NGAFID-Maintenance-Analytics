"""Development-only context versus sensor benchmark on common eligible IDs.

Reuse the original saved folds. Refit every arm on the same common training
IDs and evaluate on the same validation IDs. Never score the holdout.
"""
import argparse
import json
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning

import run_focused_baseline as baseline
import run_positive_rpm_sensitivity as reference_checks

DATA = baseline.DATA
REFERENCE = baseline.OUTPUT
OUTPUT = baseline.ROOT / "reports/context_baseline_development_v1"
CONTEXT_FEATURES = ["recorded_rows", "OAT__mean"]
FEATURE_SETS = {
    "majority_class": CONTEXT_FEATURES,
    "context_only": CONTEXT_FEATURES,
    "sensors_only": baseline.BASELINE_FEATURES,
    "sensors_plus_context": baseline.BASELINE_FEATURES + CONTEXT_FEATURES,
}


def hashes(data=DATA, reference=REFERENCE):
    return reference_checks.hashes(data, reference)


def check_support(common, n_splits):
    baseline.check_cv_support(common, n_splits)
    if common.flight_id.duplicated().any() or not common.partition.eq("development").all():
        raise ValueError("Only unique development associations are allowed.")
    if not np.isfinite(common[baseline.BASELINE_FEATURES + CONTEXT_FEATURES]).all().all():
        raise ValueError("Every arm must use the same finite, eligible features.")
    if not common.context_comparison_eligible.all():
        raise ValueError("Ineligible association in the common cohort.")
    if not common.recorded_rows.gt(0).all() or not common.recorded_rows.eq(np.floor(common.recorded_rows)).all():
        raise ValueError("Recording counts must be positive integers.")
    if not pd.api.types.is_integer_dtype(common.fold):
        raise ValueError("Expected original integer fold assignments.")
    for category in baseline.CATEGORIES:
        group = common[common.maintenance_label.eq(category)]
        if set(group.fold) != set(range(1, n_splits + 1)):
            raise ValueError("An original fold has no common eligible records; do not reroll.")
        for fold in range(1, n_splits + 1):
            for side in [group[group.fold.ne(fold)], group[group.fold.eq(fold)]]:
                if set(side.target_pre_maintenance) != {0, 1}:
                    raise ValueError("A frozen training/validation fold lacks a class; do not reroll.")


def load_inputs(data=DATA, reference=REFERENCE):
    metadata = json.loads((reference / "run_metadata.json").read_text(encoding="utf-8"))
    if metadata["input_sha256"] != baseline.input_hashes(data):
        raise ValueError("Prepared inputs changed since the original baseline.")
    versions = {"scikit_learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__}
    if metadata["versions"] != versions:
        raise ValueError("Runtime versions differ from the original baseline.")
    if metadata["predictors"] != baseline.BASELINE_FEATURES or metadata["models"] != {n: repr(m) for n, m in baseline.make_models().items()}:
        raise ValueError("Original baseline model definition changed.")
    if metadata["holdout_scored"] is not False or metadata["counts"]["holdout_rows_fitted_or_scored"] != 0:
        raise ValueError("Reference must be development-only.")
    n_splits = metadata["folds"]
    development, counts = baseline.load_development(data)
    predictions = pd.read_csv(reference / "development_oof_predictions.csv")
    development = reference_checks.check_predictions(development, predictions, n_splits)
    reference_checks.check_reference_metrics(
        development, predictions, pd.read_csv(reference / "fold_metrics.csv"),
        pd.read_csv(reference / "cv_summary.csv"), n_splits,
    )
    context = pd.read_csv(data / "associations_wide.csv", usecols=[
        "flight_id", "recorded_rows", "OAT__mean", "eligible__OAT__mean",
        "baseline_core16_eligible", "baseline_core16_oat_eligible",
    ])
    for col in ["eligible__OAT__mean", "baseline_core16_eligible", "baseline_core16_oat_eligible"]:
        if context[col].isna().any() or not pd.api.types.is_bool_dtype(context[col]):
            raise ValueError("Quality flags must be nonmissing booleans.")
    expected = context.baseline_core16_eligible & context["eligible__OAT__mean"] & np.isfinite(context["OAT__mean"])
    if not context.baseline_core16_oat_eligible.eq(expected).all():
        raise ValueError("Common-cohort eligibility flag disagrees with its features.")
    context = context.drop(columns="baseline_core16_eligible").rename(columns={"baseline_core16_oat_eligible": "context_comparison_eligible"})
    development = development.merge(context, on="flight_id", how="left", validate="one_to_one")
    if development.context_comparison_eligible.isna().any():
        raise ValueError("A development ID lacks context metadata.")
    excluded = development[~development.context_comparison_eligible][[
        "flight_id", "maintenance_label", "before_after", "fold", "recorded_rows", "OAT__mean", "eligible__OAT__mean",
    ]].copy()
    excluded["reason"] = "OAT mean undefined or below 90% finite coverage; excluded from every comparison arm"
    common = development[development.context_comparison_eligible].sort_values("flight_id").reset_index(drop=True)
    check_support(common, n_splits)
    cohort = development.groupby(["maintenance_label", "before_after"]).agg(
        baseline_development_associations=("flight_id", "size"), common_context_eligible=("context_comparison_eligible", "sum"),
    ).reset_index()
    cohort["excluded_from_all_comparison_arms"] = cohort.baseline_development_associations - cohort.common_context_eligible
    counts.update({"common_development_eligible": len(common), "additional_context_exclusions": len(excluded)})
    return common, excluded, cohort, counts, n_splits


def run_comparison(common, n_splits, progress=False):
    check_support(common, n_splits)
    fold_rows, prediction_rows = [], []
    for category in baseline.CATEGORIES:
        group = common[common.maintenance_label.eq(category)].sort_values("flight_id").set_index("flight_id")
        for fold in range(1, n_splits + 1):
            train, valid = group[group.fold.ne(fold)], group[group.fold.eq(fold)]
            if set(train.index) & set(valid.index):
                raise AssertionError("Training and validation IDs overlap.")
            for arm, features in FEATURE_SETS.items():
                model = baseline.make_models()["majority_class" if arm == "majority_class" else "logistic_regression"]
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    model.fit(train[features], train.target_pre_maintenance.astype(int))
                predicted = model.predict(valid[features]).astype(int)
                fold_rows.append({
                    "maintenance_label": category, "model": arm, "fold": fold,
                    "training_associations": len(train), "validation_associations": len(valid),
                    **baseline.scores(valid.target_pre_maintenance, predicted),
                })
                for flight_id, actual, guess in zip(valid.index, valid.target_pre_maintenance, predicted):
                    prediction_rows.append({
                        "flight_id": int(flight_id), "maintenance_label": category, "partition": "development",
                        "fold": fold, "model": arm, "actual_pre_maintenance": int(actual),
                        "predicted_pre_maintenance": int(guess),
                    })
            if progress:
                print(f"Completed {category}: frozen fold {fold}/{n_splits}", flush=True)
    folds = pd.DataFrame(fold_rows)
    predictions = pd.DataFrame(prediction_rows).sort_values(["maintenance_label", "model", "flight_id"]).reset_index(drop=True)
    if len(predictions) != len(common) * len(FEATURE_SETS) or predictions.duplicated(["flight_id", "model"]).any():
        raise AssertionError("Each common ID must have exactly one prediction per arm.")
    if set(predictions.flight_id) != set(common.flight_id) or not predictions.groupby("flight_id").fold.nunique().eq(1).all():
        raise AssertionError("Common validation IDs or folds differ.")
    saved = common.set_index("flight_id").fold
    if not predictions.fold.eq(predictions.flight_id.map(saved)).all():
        raise AssertionError("A frozen fold changed.")
    rows, deltas = [], []
    for category in baseline.CATEGORIES:
        for arm in FEATURE_SETS:
            f = folds[folds.maintenance_label.eq(category) & folds.model.eq(arm)]
            pr = predictions[predictions.maintenance_label.eq(category) & predictions.model.eq(arm)]
            rows.append({
                "maintenance_label": category, "model": arm, "development_associations": len(pr),
                "before_associations": int(pr.actual_pre_maintenance.eq(1).sum()),
                "after_associations": int(pr.actual_pre_maintenance.eq(0).sum()),
                "cv_macro_f1_mean": float(f.macro_f1.mean()), "cv_macro_f1_sd": float(f.macro_f1.std(ddof=1)),
                **{"oof_"+key:val for key,val in baseline.scores(pr.actual_pre_maintenance, pr.predicted_pre_maintenance).items()},
            })
        paired = folds[folds.maintenance_label.eq(category)].pivot(index="fold", columns="model", values="macro_f1")
        for left,right in [("sensors_only","context_only"),("sensors_plus_context","context_only"),("sensors_plus_context","sensors_only")]:
            delta=paired[left]-paired[right]
            deltas.append({"maintenance_label":category,"comparison":left+" minus "+right,
                           "paired_macro_f1_change_mean":float(delta.mean()),"paired_macro_f1_change_sd":float(delta.std(ddof=1))})
    return folds, pd.DataFrame(rows), predictions, pd.DataFrame(deltas)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only",action="store_true")
    args=parser.parse_args()
    if not args.validate_only and OUTPUT.exists():
        raise FileExistsError("Context results already exist; no fitting or overwriting was performed.")
    original_hashes=hashes(DATA,REFERENCE)
    common,excluded,cohort,counts,n=load_inputs(DATA,REFERENCE)
    print("Input hashes, original folds, reference metrics and common-cohort support verified.")
    print(cohort.to_string(index=False));print(json.dumps(counts,indent=2))
    if args.validate_only:
        print("Validation only. No models fitted and no reports written.")
        return
    folds,summary,predictions,deltas=run_comparison(common,n,progress=True)
    if hashes(DATA,REFERENCE)!=original_hashes:
        raise ValueError("An existing input or reference changed; no results saved.")
    OUTPUT.mkdir(exist_ok=False)
    for name,frame in [("context_comparison.csv",summary),("fold_metrics.csv",folds),
                       ("development_oof_predictions.csv",predictions),("paired_deltas.csv",deltas),
                       ("cohort_counts.csv",cohort),("context_exclusions.csv",excluded)]:
        frame.to_csv(OUTPUT/name,index=False,mode="x")
    metadata={
        "scope":"Development-only context benchmark; every arm refitted on identical common training and validation IDs in the original folds.",
        "input_sha256":original_hashes,"counts":counts,"folds":n,"feature_sets":FEATURE_SETS,
        "logistic_regression":repr(baseline.make_models()["logistic_regression"]),
        "new_cv_estimators_fitted":len(baseline.CATEGORIES)*n*len(FEATURE_SETS),
        "folds_reassigned":False,"original_sensor_predictions_reused":False,
        "holdout_scored":False,"final_models_fitted":0,"imputation":False,"balancing":False,
        "hyperparameter_tuning":False,"threshold_tuning":False,"positive_rpm_filter_applied":False,
        "versions":{"scikit_learn":sklearn.__version__,"pandas":pd.__version__,"numpy":np.__version__},
        "limitations":[
            "Context-only uses recorded rows and OAT mean, not matched operating conditions or verified airborne duration.",
            "Sensor-only is refitted on the common context-eligible cohort; do not substitute the earlier larger-cohort scores.",
            "All arms retain original folds and require identical common training and validation populations.",
            "Association-level splits cannot guarantee aircraft/event independence; earlier EDA used the full source.",
            "Fold changes and SDs are descriptive, not significance tests, causal effects or confidence intervals.",
            "Whole-record summaries predict timing labels, not faults, health, onset or future maintenance risk.",
        ],
    }
    with (OUTPUT/"run_metadata.json").open("x",encoding="utf-8") as f:json.dump(metadata,f,indent=2)
    print(summary[["maintenance_label","model","development_associations","cv_macro_f1_mean","cv_macro_f1_sd","oof_accuracy","oof_balanced_accuracy"]].round(4).to_string(index=False))
    print("Saved:",OUTPUT)
    print("Holdout was not fitted or scored. Existing data, splits and results were not changed.")


if __name__=="__main__":main()
