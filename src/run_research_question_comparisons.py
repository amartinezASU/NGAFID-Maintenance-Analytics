"""Frozen-fold development comparisons for the two research questions.

New outputs only. Run --prepare, inspect eligibility, then --fit. The original
papers, features, partitions, CV folds and reserved test records are unchanged.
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

import run_focused_baseline as baseline
import run_positive_rpm_sensitivity as reference

ROOT = baseline.ROOT
OUT = ROOT / "reports/research_question_comparisons_v1"
SENSORS = ["E1 RPM", "E1 OilP", "E1 OilT", "E1 FFlow"]
TEMPORAL = [s + "__" + f for s in SENSORS for f in
            ["slope_per_1000_steps", "last_minus_first_tenth", "mean_60_step_std"]]
CONTEXT = ["OAT__mean", "IAS__mean"]
GROUPS = ["short", "medium", "long"]
RQ1_ARMS = {"pooled_summary16": baseline.BASELINE_FEATURES,
            "length_specific_summary16": baseline.BASELINE_FEATURES}
RQ2_ARMS = {"length_summary18_context": baseline.BASELINE_FEATURES + CONTEXT,
            "length_temporal30_context": baseline.BASELINE_FEATURES + TEMPORAL + CONTEXT,
            "length_summary16_sensitivity": baseline.BASELINE_FEATURES,
            "length_temporal28_sensitivity": baseline.BASELINE_FEATURES + TEMPORAL}
PROTECTED = [ROOT.parent / n for n in [
    "NGAFID Maintenance Analytics - Data Viz.docx", "NGAFID Maintenance Analytics - Data Viz.pdf",
    "EDA.docx", "EDA.pdf", "DAT 490 Methodology (revised).docx"]]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hashes():
    result = reference.hashes()
    result.update({"paper/" + p.name: sha(p) for p in PROTECTED if p.exists()})
    return result


def dump(name, value):
    with (OUT / name).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)


def write(name, frame):
    frame.to_csv(OUT / name, index=False, mode="x")


def load_development():
    metadata = json.loads((baseline.OUTPUT / "run_metadata.json").read_text())
    versions = {"scikit_learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__}
    if metadata["versions"] != versions:
        raise ValueError("Use the original project modeling environment; versions changed.")
    if metadata["input_sha256"] != baseline.input_hashes(baseline.DATA):
        raise ValueError("Original modeling inputs changed.")
    development, counts = baseline.load_development()
    predictions = pd.read_csv(baseline.OUTPUT / "development_oof_predictions.csv")
    development = reference.check_predictions(development, predictions, 5)
    reference.check_reference_metrics(development, predictions,
        pd.read_csv(baseline.OUTPUT / "fold_metrics.csv"),
        pd.read_csv(baseline.OUTPUT / "cv_summary.csv"), 5)
    cols = ["flight_id", "recorded_rows"] + CONTEXT + ["eligible__" + c for c in CONTEXT]
    context = pd.read_csv(baseline.DATA / "associations_wide.csv", usecols=cols)
    development = development.merge(context, on="flight_id", validate="one_to_one")
    development = development[development.recorded_rows.ge(300)].copy().reset_index(drop=True)
    if len(development) != 711 or not development.partition.eq("development").all():
        raise ValueError("The expected 711 development recordings changed.")
    for c in CONTEXT:
        if not development["eligible__" + c].all() or not np.isfinite(development[c]).all():
            raise ValueError("Context availability changed; review before fitting either RQ2 arm.")
    reserved = set(pd.read_csv(baseline.DATA / "split_manifest.csv").query("partition == 'holdout'").flight_id)
    if len(reserved) != 219 or set(development.flight_id) & reserved:
        raise ValueError("Reserved IDs entered development.")
    return development.sort_values("flight_id").reset_index(drop=True), counts


def temporal_features(timestep, values):
    """Predeclared features; no interpolation, learned thresholds or outcomes."""
    t = np.asarray(timestep, dtype=float)
    x = np.asarray(values, dtype=float)
    if len(t) != len(x) or len(x) < 300 or not np.isfinite(t).all() or not np.all(np.diff(t) == 1):
        raise ValueError("Expected at least 300 unique sorted consecutive timesteps.")
    finite = np.isfinite(x)
    overall = finite.mean() >= .90
    tt, xx = t[finite], x[finite]
    slope = float(np.dot(tt - tt.mean(), xx - xx.mean()) / np.dot(tt - tt.mean(), tt - tt.mean()) * 1000)
    edge = int(np.ceil(len(x) / 10))
    first, last = x[:edge], x[-edge:]
    fmask, lmask = np.isfinite(first), np.isfinite(last)
    edge_ok = bool(fmask.mean() >= .90 and lmask.mean() >= .90)
    delta = float(last[lmask].mean() - first[fmask].mean()) if fmask.any() and lmask.any() else np.nan
    # Complete, nonoverlapping windows aligned to the first recorded timestep.
    # A final incomplete (<60 positions) window is not used for variability.
    windows = x[:len(x) // 60 * 60].reshape(-1, 60)
    usable = np.isfinite(windows).sum(axis=1) >= 54
    window_sds = [np.std(w[np.isfinite(w)], ddof=1) for w in windows[usable]]
    variability = float(np.mean(window_sds)) if window_sds else np.nan
    window_ok = bool(usable.mean() >= .90)
    good = bool(overall and edge_ok and window_ok and np.isfinite([slope, delta, variability]).all())
    return {
        "slope_per_1000_steps": slope, "last_minus_first_tenth": delta,
        "mean_60_step_std": variability, "eligible": good,
        "finite_count": int(finite.sum()), "recorded_rows": len(x),
        "first_tenth_rows": edge, "first_tenth_finite": int(fmask.sum()),
        "last_tenth_finite": int(lmask.sum()), "complete_windows": len(windows),
        "qualifying_windows": int(usable.sum()), "overall_coverage_pass": bool(overall),
        "edge_coverage_pass": edge_ok, "window_coverage_pass": window_ok,
    }


def boundaries(training):
    q = np.quantile(np.asarray(training, dtype=float), [1 / 3, 2 / 3], method="linear")
    if not np.isfinite(q).all() or q[0] >= q[1]:
        raise ValueError("Cannot form three meaningful training-only length groups.")
    return q


def assign(lengths, cutoffs):
    return np.asarray(GROUPS)[np.searchsorted(cutoffs, np.asarray(lengths), side="left")]


def prepare():
    if OUT.exists():
        raise FileExistsError("New output folder already exists; nothing overwritten.")
    original = hashes()
    dev, counts = load_development()
    OUT.mkdir()
    dump("protocol.json", {
        "input_sha256": original, "original_counts": counts, "minimum_recorded_rows": 300,
        "folds": "Original category-specific 5-fold assignments; no reroll or tuning",
        "target": "before=1; after=0", "threshold": .50,
        "length_groups": "Per category and fold, linear 1/3 and 2/3 quantiles of RQ1 training recorded_rows only. Equal values stay together. Short <=q1; medium q1<x<=q2; long >q2.",
        "RQ1": RQ1_ARMS, "RQ2_primary": {k:v for k,v in RQ2_ARMS.items() if "context" in k},
        "RQ2_sensitivity": {k:v for k,v in RQ2_ARMS.items() if "sensitivity" in k},
        "temporal_definition": {
            "slope": "OLS slope of observed finite readings versus original timestep, expressed per 1000 indexed steps",
            "change": "Finite mean of last ceil(N/10) positions minus finite mean of first ceil(N/10) positions",
            "variability": "Unweighted average sample SD in complete nonoverlapping 60-position windows; trailing partial window omitted",
            "quality": "At least 90% finite overall and separately in each edge; a qualifying window has >=54/60 finite. At least 90% complete windows must qualify. Average only qualifying windows; no interpolation or imputation.",
        },
        "RQ2_population": "All 12 temporal features plus 16 summary and 2 context features must qualify. Both arms refit on identical eligible training/validation IDs within original RQ1 length boundaries.",
        "preprocessing": "Training-only StandardScaler per fitted model; fixed original logistic regression settings",
        "heldout_test_fitted_or_scored": 0, "positive_RPM_filter": False,
        "decisions_before_new_scores": True,
    })
    write("rq1_development_records.csv", dev)
    print("Protocol saved before new feature extraction or fitting. Reading only 711 development IDs.", flush=True)
    source = ds.dataset(ROOT / "data/raw/all_flights/one_parq", format="parquet")
    raw = source.to_table(columns=["Master Index", "timestep"] + SENSORS,
        filter=ds.field("Master Index").isin(dev.flight_id.tolist())).to_pandas(ignore_metadata=True)
    raw = raw.rename(columns={"Master Index": "flight_id"}).sort_values(["flight_id", "timestep"])
    if set(raw.flight_id) != set(dev.flight_id) or raw.duplicated(["flight_id", "timestep"]).any():
        raise ValueError("Unexpected raw IDs or duplicate keys.")
    lookup = dev.set_index("flight_id")
    rows, quality = [], []
    for i, (fid, group) in enumerate(raw.groupby("flight_id", sort=True), 1):
        meta = lookup.loc[fid]
        if len(group) != meta.recorded_rows:
            raise ValueError("Raw recording length differs from prepared length.")
        row = {"flight_id": int(fid), "temporal_eligible": True}
        for sensor in SENSORS:
            values = group[sensor].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            stats = [finite.mean(), finite.std(ddof=1), finite.min(), finite.max()]
            saved = [meta[sensor + "__" + st] for st in ["mean", "std", "min", "max"]]
            np.testing.assert_allclose(stats, saved, rtol=1e-9, atol=1e-9)
            result = temporal_features(group.timestep.to_numpy(), values)
            row.update({sensor + "__" + f: result[f] for f in
                       ["slope_per_1000_steps", "last_minus_first_tenth", "mean_60_step_std"]})
            row["temporal_eligible"] &= result["eligible"]
            quality.append({"flight_id": int(fid), "sensor": sensor, **result})
        rows.append(row)
        if i % 100 == 0:
            print(f"Verified and summarized {i}/711 development recordings", flush=True)
    temporal = pd.DataFrame(rows)
    if hashes() != original:
        raise ValueError("An original input/paper changed; review before using outputs.")
    write("temporal_features.csv", temporal)
    write("temporal_quality.csv", pd.DataFrame(quality))
    write("temporal_exclusions.csv", dev.merge(temporal, on="flight_id").query("not temporal_eligible"))
    counts = dev.merge(temporal[["flight_id", "temporal_eligible"]], on="flight_id").groupby(
        ["maintenance_label", "before_after"]).agg(rq1_recordings=("flight_id", "size"), rq2_recordings=("temporal_eligible", "sum")).reset_index()
    write("cohort_counts.csv", counts)
    dump("feature_build.json", {"raw_rows_read": len(raw), "records": len(temporal),
        "RQ2_eligible": int(temporal.temporal_eligible.sum()), "holdout_raw_ids_read": 0,
        "all_16_raw_summary_checks_passed": True,
        "versions": {"python_sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}})
    print(counts.to_string(index=False), flush=True)


def fit_one(train, valid, features):
    if train.empty or valid.empty or set(train.target_pre_maintenance) != {0, 1}:
        raise ValueError("Unsupported subgroup; do not reroll folds or silently substitute a model.")
    if set(train.flight_id) & set(valid.flight_id):
        raise AssertionError("Training and validation overlap.")
    if not np.isfinite(train[features]).all().all() or not np.isfinite(valid[features]).all().all():
        raise ValueError("Undefined model inputs; no imputation permitted.")
    model = baseline.make_models()["logistic_regression"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(train[features], train.target_pre_maintenance.astype(int))
    np.testing.assert_allclose(model["scale"].mean_, train[features].mean(), rtol=1e-12, atol=1e-12)
    probability = model.predict_proba(valid[features])[:, list(model.classes_).index(1)]
    guess = (probability >= .50).astype(int)
    return probability, guess


def fit():
    if (OUT / "run_metadata.json").exists() or (OUT / "predictions.csv").exists():
        raise FileExistsError("Results already exist; no refitting or overwriting.")
    protocol = json.loads((OUT / "protocol.json").read_text())
    if hashes() != protocol["input_sha256"]:
        raise ValueError("Protected inputs or paper changed since preparation; review first.")
    dev, _ = load_development()
    saved = pd.read_csv(OUT / "rq1_development_records.csv")
    pd.testing.assert_frame_equal(dev, saved, check_dtype=False)
    temporal = pd.read_csv(OUT / "temporal_features.csv")
    rq2 = dev.merge(temporal, on="flight_id", validate="one_to_one").query("temporal_eligible").copy()
    if not np.isfinite(rq2[baseline.BASELINE_FEATURES + TEMPORAL + CONTEXT]).all().all():
        raise ValueError("RQ2 eligibility failed.")
    predictions, training, cutoffs, context = [], [], [], []
    for category in baseline.CATEGORIES:
        group = dev[dev.maintenance_label.eq(category)].copy()
        for fold in range(1, 6):
            tr, va = group[group.fold.ne(fold)].copy(), group[group.fold.eq(fold)].copy()
            q = boundaries(tr.recorded_rows)
            tr["length_group"], va["length_group"] = assign(tr.recorded_rows, q), assign(va.recorded_rows, q)
            cutoffs.append({"maintenance_label": category, "fold": fold,
                "short_max_rows": q[0], "medium_max_rows": q[1],
                "training_recordings": len(tr), "validation_recordings": len(va)})
            for question, cohorts, arms in [("RQ1", (tr, va), RQ1_ARMS),
                    ("RQ2", (tr.merge(temporal, on="flight_id").query("temporal_eligible"),
                              va.merge(temporal, on="flight_id").query("temporal_eligible")), RQ2_ARMS)]:
                t, v = cohorts
                for name, features in arms.items():
                    model_groups = ["all"] if name.startswith("pooled") else GROUPS
                    for band in model_groups:
                        tt = t if band == "all" else t[t.length_group.eq(band)]
                        vv = v if band == "all" else v[v.length_group.eq(band)]
                        if vv.empty:
                            raise ValueError("An empty validation subgroup needs explicit review.")
                        p, guess = fit_one(tt, vv, features)
                        training.append({"question": question, "maintenance_label": category, "fold": fold,
                            "model": name, "model_length_group": band, "features": len(features),
                            "training_recordings": len(tt), "training_before": int(tt.target_pre_maintenance.sum()),
                            "training_after": int(len(tt) - tt.target_pre_maintenance.sum()),
                            "validation_recordings": len(vv),
                            "training_ids_sha256": hashlib.sha256(",".join(map(str,sorted(tt.flight_id))).encode()).hexdigest(),
                            "validation_ids_sha256": hashlib.sha256(",".join(map(str,sorted(vv.flight_id))).encode()).hexdigest()})
                        for r, prob, pred in zip(vv.itertuples(), p, guess):
                            predictions.append({"question": question, "flight_id": int(r.flight_id),
                                "maintenance_label": category, "fold": fold, "length_group": r.length_group,
                                "model": name, "actual": int(r.target_pre_maintenance),
                                "predicted": int(pred), "probability_before": float(prob), "partition": "development"})
                if question == "RQ2":
                    for (band, timing), sub in v.groupby(["length_group", "before_after"]):
                        for sensor in CONTEXT:
                            context.append({"maintenance_label": category, "fold": fold, "length_group": band,
                                "before_after": timing, "context": sensor, "recordings": len(sub),
                                "median": float(sub[sensor].median()), "q1": float(sub[sensor].quantile(.25)),
                                "q3": float(sub[sensor].quantile(.75))})
            print(f"Completed both research questions: {category}, saved fold {fold}/5", flush=True)
    pr = pd.DataFrame(predictions)
    if pr.duplicated(["question", "flight_id", "model"]).any():
        raise AssertionError("Duplicate out-of-fold predictions.")
    for question, records, arms in [("RQ1", dev, RQ1_ARMS), ("RQ2", rq2, RQ2_ARMS)]:
        sub = pr[pr.question.eq(question)]
        if len(sub) != len(records) * len(arms):
            raise AssertionError("Missing out-of-fold predictions.")
        for _, arm in sub.groupby("model"):
            if set(arm.flight_id) != set(records.flight_id):
                raise AssertionError("Competing models must score identical IDs.")
        if sub.groupby("flight_id").fold.nunique().max() != 1 or sub.groupby("flight_id").length_group.nunique().max() != 1:
            raise AssertionError("Paired folds or length groups changed.")
    fold_rows, summaries, subgroup = [], [], []
    for (question, category, model), part in pr.groupby(["question", "maintenance_label", "model"]):
        fold_scores = []
        for fold, v in part.groupby("fold"):
            score = baseline.scores(v.actual, v.predicted)
            fold_scores.append(score["macro_f1"])
            fold_rows.append({"question": question, "maintenance_label": category, "model": model,
                              "fold": fold, "recordings": len(v), **score})
        summaries.append({"question": question, "maintenance_label": category, "model": model,
            "recordings": len(part), "before": int(part.actual.sum()), "after": int(len(part)-part.actual.sum()),
            "cv_macro_f1_mean": float(np.mean(fold_scores)), "cv_macro_f1_sd": float(np.std(fold_scores, ddof=1)),
            **{"oof_"+k:val for k,val in baseline.scores(part.actual, part.predicted).items()}})
        for band, v in part.groupby("length_group"):
            subgroup.append({"question": question, "maintenance_label": category, "model": model,
                "length_group": band, "recordings": len(v), "before": int(v.actual.sum()),
                "after": int(len(v)-v.actual.sum()), **baseline.scores(v.actual, v.predicted)})
    fold_frame = pd.DataFrame(fold_rows)
    changes = []
    pairs = [("RQ1", "pooled_summary16", "length_specific_summary16"),
             ("RQ2", "length_summary18_context", "length_temporal30_context"),
             ("RQ2", "length_summary16_sensitivity", "length_temporal28_sensitivity")]
    for question, left, right in pairs:
        for category in baseline.CATEGORIES:
            sub = fold_frame[(fold_frame.question.eq(question)) & fold_frame.maintenance_label.eq(category)]
            wide = sub.pivot(index="fold", columns="model", values="macro_f1")
            delta = wide[right] - wide[left]
            changes.append({"question": question, "maintenance_label": category, "comparison": right+" minus "+left,
                "mean_paired_macro_f1_change": float(delta.mean()), "sd_paired_change": float(delta.std(ddof=1)),
                "folds_improved": int((delta > 0).sum()), "folds_declined": int((delta < 0).sum())})
    if hashes() != protocol["input_sha256"]:
        raise ValueError("Protected input changed during fitting; no result reports written.")
    for name, frame in [("predictions.csv", pr), ("fold_metrics.csv", fold_frame),
            ("model_summary.csv", pd.DataFrame(summaries)), ("length_group_results.csv", pd.DataFrame(subgroup)),
            ("training_support.csv", pd.DataFrame(training)), ("length_cutoffs.csv", pd.DataFrame(cutoffs)),
            ("context_review.csv", pd.DataFrame(context)), ("paired_changes.csv", pd.DataFrame(changes))]:
        write(name, frame)
    dump("run_metadata.json", {"scope": "Exploratory development-only RQ1 and RQ2 comparisons",
        "input_sha256": protocol["input_sha256"], "rq1_records": len(dev), "rq2_records": len(rq2),
        "estimators_fitted": len(training), "holdout_records_fitted_or_scored": 0,
        "folds_reassigned": False, "imputation": False, "balancing": False, "tuning": False,
        "model": repr(baseline.make_models()["logistic_regression"]),
        "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "output_sha256": {p.name: sha(p) for p in OUT.glob("*.csv")},
        "limitations": ["Unknown aircraft/event overlap; association-level splits only.",
            "Prior EDA inspected the full source; the reserved test split is unscored, not a guarantee of untouched exploratory information.",
            "Recording rows are not verified airborne duration.",
            "Context covariates do not match operating conditions or remove all confounding.",
            "Oil length groups have small training samples and some validation folds lack one class.",
            "Length-panel scores pool OOF predictions routed using each fold's training-only boundaries; they are not mean five-fold scores.",
            "Fold SD is descriptive, not a confidence interval or significance test.",
            "Classification predicts timing labels, not faults, health or a causal maintenance effect."]})
    print(pd.DataFrame(summaries)[["question","maintenance_label","model","recordings","cv_macro_f1_mean","cv_macro_f1_sd"]].round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    if args.prepare == args.fit:
        parser.error("Choose exactly one of --prepare or --fit.")
    prepare() if args.prepare else fit()


if __name__ == "__main__":
    main()
