"""Freeze the final comparison, then evaluate the original reserved partition once.

Use --prepare before --evaluate. Existing results and source files are never
overwritten. Report generation reads these saved predictions without refitting.
"""
import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import sklearn
from sklearn.exceptions import ConvergenceWarning

import run_focused_baseline as base
import run_research_question_comparisons as rq

ROOT = base.ROOT
OUT = ROOT / "reports/final_analysis_v1"
DATA = base.DATA
DEV = ROOT / "reports/research_question_comparisons_v1"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protected_hashes():
    paths = [DATA / n for n in base.INPUT_NAMES]
    paths += list(DEV.glob("*.csv")) + [DEV / "protocol.json", DEV / "run_metadata.json"]
    paths += list((ROOT / "reports/focused_baseline_development_v1").glob("*.csv"))
    paths += [ROOT.parent / "DAT490 Capstone Rough Draft.pdf"]
    return {str(p.relative_to(ROOT.parent)): digest(p) for p in paths}


def save_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def versions():
    return {"scikit_learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__}


def prepare():
    if OUT.exists():
        raise FileExistsError("Final protocol/results already exist; no overwrite.")
    old = json.loads((base.OUTPUT / "run_metadata.json").read_text())
    if versions() != old["versions"] or base.input_hashes(DATA) != old["input_sha256"]:
        raise ValueError("Original versions or prepared inputs changed.")
    # Only development results inform this choice. No new test predictions yet.
    OUT.mkdir()
    save_json("protocol.json", {
        "date": "2026-11-29",
        "purpose": "Complete the two prespecified research questions on the original reserved associations.",
        "selected_primary": "RQ1 pooled_summary16; category-specific logistic regression, minimum 300 recorded rows",
        "selection_reason": "Development length grouping was inconsistent and temporal gains were small; retain the simpler reference.",
        "secondary_comparisons": ["RQ1 pooled16 versus length-specific16", "RQ2 length-specific18 versus length-specific30 with identical OAT/IAS context"],
        "continuity_check": "Original 861-record baseline refit and evaluated on all 219 reserved records, reported separately.",
        "split": "Original split_manifest.csv; no reassignment or seed search",
        "target": "before=1, after=0; timing classification only",
        "settings": "StandardScaler fitted only on training; LogisticRegression C=1, lbfgs, max_iter=5000, tol=1e-4; no class weights; threshold 0.50",
        "length_cutoffs": "Category-specific 1/3 and 2/3 quantiles of all 711 eligible development lengths; reuse for both RQs",
        "RQ2_features_and_quality": "Exactly the existing 12 temporal definitions and coverage rules; both arms use common eligible records",
        "rules": ["No model, threshold or feature tuning after scoring", "No balancing, interpolation or imputation", "No positive-RPM filter", "Do not select the best test model", "No significance claims from dependent associations"],
        "versions": versions(), "protected_sha256": protected_hashes(),
        "analysis_script_sha256": digest(__file__),
        "holdout_predictions_at_freeze": 0,
    })
    print("Final protocol frozen before evaluation.", flush=True)


def fit_predict(train, test, features, model_name="logistic_regression"):
    if set(train.flight_id) & set(test.flight_id):
        raise AssertionError("Training and test IDs overlap.")
    if set(train.target_pre_maintenance) != {0, 1}:
        raise ValueError("Training subgroup lacks a class.")
    if not np.isfinite(train[features]).all().all() or not np.isfinite(test[features]).all().all():
        raise ValueError("Undefined predictors.")
    model = base.make_models()[model_name]
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(train[features], train.target_pre_maintenance.astype(int))
    if model_name == "logistic_regression":
        np.testing.assert_allclose(model["scale"].mean_, train[features].mean(), rtol=1e-12, atol=1e-12)
    prob = model.predict_proba(test[features])[:, list(model.classes_).index(1)]
    guess = (prob >= .50).astype(int)
    return model, prob, guess


def evaluate():
    if (OUT / "predictions.csv").exists() or (OUT / "evaluation_started.json").exists():
        raise FileExistsError("Evaluation has already started; inspect saved work, do not rerun.")
    protocol = json.loads((OUT / "protocol.json").read_text())
    if protocol["protected_sha256"] != protected_hashes() or protocol["versions"] != versions():
        raise ValueError("Frozen inputs/environment changed.")
    if protocol["analysis_script_sha256"] != digest(__file__):
        raise ValueError("Script changed after protocol freeze.")
    save_json("evaluation_started.json", {"protocol_sha256": digest(OUT / "protocol.json")})
    wide = pd.read_csv(DATA / "associations_wide.csv")
    manifest = pd.read_csv(DATA / "split_manifest.csv")
    data = wide.merge(manifest[["flight_id", "partition"]], on="flight_id", validate="one_to_one")
    if not data.target_pre_maintenance.eq(data.before_after.eq("before").astype(int)).all():
        raise AssertionError("Target does not agree with timing.")
    core = data[data.baseline_core16_eligible].copy()
    original_train = core[core.partition.eq("development")].copy()
    original_test = core[core.partition.eq("holdout")].copy()
    assert len(original_train) == 861 and len(original_test) == 219
    train = original_train[original_train.recorded_rows.ge(300)].copy()
    test = original_test[original_test.recorded_rows.ge(300)].copy()
    assert len(train) == 711 and len(test) == 183
    cuts = []
    for category in base.CATEGORIES:
        q = rq.boundaries(train.loc[train.maintenance_label.eq(category), "recorded_rows"])
        cuts.append({"maintenance_label": category, "short_upper_rows": float(q[0]), "medium_upper_rows": float(q[1])})
        for frame in [train, test]:
            mask = frame.maintenance_label.eq(category)
            frame.loc[mask, "length_group"] = rq.assign(frame.loc[mask, "recorded_rows"], q)
    # Build temporal features only for held-out IDs that satisfy length eligibility.
    raw = ds.dataset(ROOT / "data/raw/all_flights/one_parq", format="parquet").to_table(
        columns=["Master Index", "timestep"] + rq.SENSORS,
        filter=ds.field("Master Index").isin(test.flight_id.tolist())).to_pandas(ignore_metadata=True)
    raw = raw.rename(columns={"Master Index": "flight_id"}).sort_values(["flight_id", "timestep"])
    assert set(raw.flight_id) == set(test.flight_id)
    assert not raw.duplicated(["flight_id", "timestep"]).any()
    temporal_rows, quality = [], []
    lookup = test.set_index("flight_id")
    for fid, group in raw.groupby("flight_id", sort=True):
        assert len(group) == lookup.loc[fid, "recorded_rows"]
        row = {"flight_id": int(fid), "temporal_eligible": True}
        for sensor in rq.SENSORS:
            arr = group[sensor].to_numpy(dtype=float)
            finite = arr[np.isfinite(arr)]
            np.testing.assert_allclose(
                [finite.mean(), finite.std(ddof=1), finite.min(), finite.max()],
                [lookup.loc[fid, sensor + "__" + s] for s in ["mean", "std", "min", "max"]],
                rtol=1e-9, atol=1e-9)
            result = rq.temporal_features(group.timestep.to_numpy(), arr)
            row.update({sensor + "__" + s: result[s] for s in ["slope_per_1000_steps", "last_minus_first_tenth", "mean_60_step_std"]})
            row["temporal_eligible"] &= result["eligible"]
            quality.append({"flight_id": int(fid), "sensor": sensor, **result})
        temporal_rows.append(row)
    temporal_test = pd.DataFrame(temporal_rows)
    temporal_train = pd.read_csv(DEV / "temporal_features.csv")
    tr2 = train.merge(temporal_train, on="flight_id", validate="one_to_one")
    te2 = test.merge(temporal_test, on="flight_id", validate="one_to_one")
    context_flags = ["eligible__" + c for c in rq.CONTEXT]
    for frame in [tr2, te2]:
        frame["rq2_eligible"] = frame.temporal_eligible & frame[context_flags].all(axis=1)
        frame["rq2_eligible"] &= np.isfinite(frame[rq.CONTEXT]).all(axis=1)
    excluded = te2.loc[~te2.rq2_eligible, ["flight_id", "maintenance_label", "before_after", "temporal_eligible"]].copy()
    tr2 = tr2[tr2.rq2_eligible].copy()
    te2 = te2[te2.rq2_eligible].copy()
    assert len(tr2) == 710
    predictions, summaries, support, coefficients = [], [], [], []

    def run(question, arm, training, testing, features, grouped=False, model_name="logistic_regression"):
        for category in base.CATEGORIES:
            ct = training[training.maintenance_label.eq(category)]
            cv = testing[testing.maintenance_label.eq(category)]
            for band in rq.GROUPS if grouped else ["all"]:
                tt = ct[ct.length_group.eq(band)] if grouped else ct
                vv = cv[cv.length_group.eq(band)] if grouped else cv
                if vv.empty:
                    raise ValueError("A reserved subgroup is empty; explicit review required.")
                model, prob, pred = fit_predict(tt, vv, features, model_name)
                support.append({"question": question, "model": arm, "maintenance_label": category,
                    "length_group": band, "training": len(tt), "training_before": int(tt.target_pre_maintenance.sum()),
                    "training_after": int(len(tt)-tt.target_pre_maintenance.sum()), "test": len(vv),
                    "training_ids_sha256": digest_ids(tt.flight_id), "test_ids_sha256": digest_ids(vv.flight_id)})
                for record, p, guess in zip(vv.itertuples(), prob, pred):
                    predictions.append({"question": question, "model": arm, "maintenance_label": category,
                        "flight_id": int(record.flight_id), "partition": "holdout", "actual": int(record.target_pre_maintenance),
                        "predicted": int(guess), "probability_before": float(p),
                        "length_group": getattr(record, "length_group", "all")})
                if question == "RQ1" and arm == "pooled_summary16":
                    for feature, coefficient in zip(features, model["classifier"].coef_[0]):
                        coefficients.append({"maintenance_label": category, "feature": feature,
                            "standardized_coefficient": float(coefficient)})
            print("Completed", question, arm, category, flush=True)

    for name in ["majority_class", "logistic_regression"]:
        run("original_baseline", name, original_train, original_test, base.BASELINE_FEATURES, model_name=name)
    run("RQ1", "majority_class", train, test, base.BASELINE_FEATURES, model_name="majority_class")
    run("RQ1", "pooled_summary16", train, test, base.BASELINE_FEATURES)
    run("RQ1", "length_specific_summary16", train, test, base.BASELINE_FEATURES, grouped=True)
    run("RQ2", "length_summary18_context", tr2, te2, base.BASELINE_FEATURES + rq.CONTEXT, grouped=True)
    run("RQ2", "length_temporal30_context", tr2, te2, base.BASELINE_FEATURES + rq.TEMPORAL + rq.CONTEXT, grouped=True)
    pred = pd.DataFrame(predictions)
    assert not pred.duplicated(["question", "model", "flight_id"]).any()
    for (question, arm, category), group in pred.groupby(["question", "model", "maintenance_label"]):
        summaries.append({"question": question, "model": arm, "maintenance_label": category,
            "test_records": len(group), "before": int(group.actual.sum()), "after": int(len(group)-group.actual.sum()),
            **base.scores(group.actual, group.predicted)})
    for question, arms in [("RQ1", ["majority_class", "pooled_summary16", "length_specific_summary16"]),
                           ("RQ2", ["length_summary18_context", "length_temporal30_context"])]:
        expected = set(test.flight_id if question == "RQ1" else te2.flight_id)
        for arm in arms:
            assert set(pred.loc[pred.question.eq(question) & pred.model.eq(arm), "flight_id"]) == expected
    subgroup = []
    for keys, group in pred[pred.question.isin(["RQ1", "RQ2"])].groupby(["question", "model", "maintenance_label", "length_group"]):
        subgroup.append(dict(zip(["question", "model", "maintenance_label", "length_group"], keys),
            test_records=len(group), before=int(group.actual.sum()), after=int(len(group)-group.actual.sum()),
            **base.scores(group.actual, group.predicted)))
    tables = {"predictions.csv": pred, "model_summary.csv": pd.DataFrame(summaries),
        "subgroup_metrics.csv": pd.DataFrame(subgroup), "training_support.csv": pd.DataFrame(support),
        "length_cutoffs.csv": pd.DataFrame(cuts), "temporal_quality.csv": pd.DataFrame(quality),
        "temporal_test_features.csv": temporal_test, "rq2_test_exclusions.csv": excluded,
        "selected_model_coefficients.csv": pd.DataFrame(coefficients)}
    cohorts = []
    for name, frame in [("original_development", original_train), ("original_test", original_test),
                        ("RQ1_development", train), ("RQ1_test", test), ("RQ2_development", tr2), ("RQ2_test", te2)]:
        for (category, timing), group in frame.groupby(["maintenance_label", "before_after"]):
            cohorts.append({"cohort": name, "maintenance_label": category, "before_after": timing, "records": len(group)})
    tables["cohort_counts.csv"] = pd.DataFrame(cohorts)
    if protected_hashes() != protocol["protected_sha256"]:
        raise AssertionError("Protected inputs changed during final analysis.")
    for name, frame in tables.items():
        frame.to_csv(OUT / name, index=False, mode="x")
    save_json("evaluation.json", {"versions": versions(), "original_test_records": len(original_test),
        "rq1_test_records": len(test), "rq2_test_records": len(te2), "rq2_development_records": len(tr2),
        "test_length_exclusions": len(original_test)-len(test), "raw_test_rows": len(raw),
        "protected_inputs_unchanged": True, "training_test_id_overlap": 0,
        "raw_test_summary_reconciliation": "all 16 summaries passed for all 183 recordings",
        "tuning_after_test": False, "estimators_fitted": len(support),
        "output_sha256": {name: digest(OUT/name) for name in tables}})
    print(pd.DataFrame(summaries)[["question", "model", "maintenance_label", "test_records", "macro_f1", "accuracy", "before_recall", "after_recall"]].round(4).to_string(index=False))


def digest_ids(values):
    return hashlib.sha256(",".join(map(str, sorted(values))).encode()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.prepare == args.evaluate:
        parser.error("Choose exactly one action.")
    prepare() if args.prepare else evaluate()
