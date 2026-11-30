"""Validate the focused export, pivot saved values, and freeze an exploratory split.

No fitting, scaling, imputation, balancing, or model evaluation takes place here.
Outputs are new ML data intermediates; existing files and PostgreSQL are untouched.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = [
    "engine failure/fire/time out",
    "cylinder compression issue",
    "oil leak/pressure issue",
]
SENSORS = [
    "volt1", "volt2", "amp1", "amp2", "FQtyL", "FQtyR", "E1 FFlow",
    "E1 OilT", "E1 OilP", "E1 RPM", "E1 CHT1", "E1 CHT2", "E1 CHT3",
    "E1 CHT4", "E1 EGT1", "E1 EGT2", "E1 EGT3", "E1 EGT4", "OAT",
    "IAS", "VSpd", "NormAc", "AltMSL",
]
STATS = ["mean", "std", "min", "max"]
FEATURES = [f"{sensor}__{stat}" for sensor in SENSORS for stat in STATS]
CORE_SENSORS = ["E1 RPM", "E1 OilP", "E1 OilT", "E1 FFlow"]
BASELINE_FEATURES = [f"{sensor}__{stat}" for sensor in CORE_SENSORS for stat in STATS]
META = [
    "flight_id", "maintenance_label", "before_after", "target_pre_maintenance",
    "recorded_rows", "band_start_rows", "band_end_rows",
]
REQUIRED = META + [
    "feature", "value", "n_observed", "n_total", "finite_coverage_pct",
    "eligible_for_analysis",
]
SEED = 42
HOLDOUT_FRACTION = 0.20


def validate_export(frame):
    if set(frame.columns) != set(REQUIRED) or frame.columns.duplicated().any():
        raise ValueError("Unexpected export columns.")
    frame = frame.copy()
    if frame.empty or frame.drop(columns="value").isna().any().any():
        raise ValueError("Empty export or missing keys/metadata/quality fields.")
    integer_columns = [
        "flight_id", "target_pre_maintenance", "recorded_rows", "band_start_rows",
        "band_end_rows", "n_observed", "n_total",
    ]
    for column in integer_columns:
        if not pd.api.types.is_integer_dtype(frame[column]):
            raise ValueError(f"Expected integer column: {column}")
    flags = frame.eligible_for_analysis
    if not pd.api.types.is_bool_dtype(flags):
        flags = flags.astype(str).str.lower().map({"true": True, "false": False, "t": True, "f": False})
        if flags.isna().any():
            raise ValueError("Invalid eligibility flag.")
        frame["eligible_for_analysis"] = flags.astype(bool)
    if set(frame.maintenance_label) != set(CATEGORIES):
        raise ValueError("Expected exactly the three approved maintenance categories.")
    if not frame.before_after.isin(["before", "after"]).all():
        raise ValueError("Only before/after associations belong in this export.")
    if not frame.target_pre_maintenance.eq(frame.before_after.eq("before").astype(int)).all():
        raise ValueError("Target must be 1 before and 0 after maintenance.")
    if frame.duplicated(["flight_id", "feature"]).any():
        raise ValueError("Duplicate association/feature keys; do not aggregate them.")
    if set(frame.feature) != set(FEATURES):
        raise ValueError("Unexpected 92-feature vocabulary.")
    if not frame.groupby("flight_id").size().eq(len(FEATURES)).all():
        raise ValueError("Each association must have all 92 feature records.")
    if not frame.groupby("flight_id")[META[1:]].nunique(dropna=False).eq(1).all().all():
        raise ValueError("Inconsistent metadata within an association.")
    if (frame.flight_id <= 0).any() or (frame.n_total <= 0).any():
        raise ValueError("IDs and recorded counts must be positive.")
    if not frame.n_observed.between(0, frame.n_total).all():
        raise ValueError("Observed counts outside recorded counts.")
    if not frame.recorded_rows.eq(frame.n_total).all():
        raise ValueError("Recording lengths disagree with recorded-row counts.")
    if not frame.band_start_rows.eq((frame.recorded_rows // 1000) * 1000).all():
        raise ValueError("Incorrect recording-row band start.")
    if not frame.band_end_rows.eq(frame.band_start_rows + 999).all():
        raise ValueError("Incorrect recording-row band end.")
    if not pd.api.types.is_numeric_dtype(frame.value) or np.isinf(frame.value).any():
        raise ValueError("Feature values must be numeric or missing, never infinite.")
    coverage = 100 * frame.n_observed / frame.n_total
    if not np.isfinite(frame.finite_coverage_pct).all() or not np.allclose(
        coverage, frame.finite_coverage_pct, atol=0.000051, rtol=0
    ):
        raise ValueError("Saved coverage disagrees with source counts.")
    expected = (frame.n_observed / frame.n_total >= 0.90) & np.isfinite(frame.value)
    if not frame.eligible_for_analysis.eq(expected).all():
        raise ValueError("Eligibility disagrees with finite values and 90% coverage.")
    return frame


def assign_partitions(metadata, seed=SEED, holdout_fraction=HOLDOUT_FRACTION):
    """Stratify by category/timing using ID-only seeded hashes, not sensor values."""
    if not 0 < holdout_fraction < 1:
        raise ValueError("Holdout fraction must be between zero and one.")
    if metadata.flight_id.isna().any() or metadata.flight_id.duplicated().any():
        raise ValueError("Split metadata needs unique nonmissing association IDs.")
    manifest = metadata[["flight_id", "maintenance_label", "before_after"]].copy()
    manifest["partition"] = "development"
    for _, group in manifest.groupby(["maintenance_label", "before_after"], sort=True):
        if len(group) < 2:
            raise ValueError("A stratum cannot appear in both partitions.")
        ranked = sorted(
            group.flight_id.astype(int),
            key=lambda flight_id: (
                hashlib.sha256(f"ngafid-focused-v1|{seed}|{flight_id}".encode()).hexdigest(),
                flight_id,
            ),
        )
        n_test = min(len(group) - 1, max(1, math.ceil(len(group) * holdout_fraction)))
        selected = set(ranked[:n_test])
        manifest.loc[group.index[group.flight_id.isin(selected)], "partition"] = "holdout"
    return manifest.sort_values("flight_id").reset_index(drop=True)


def prepare(frame):
    frame = validate_export(frame)
    metadata = frame[META].drop_duplicates().sort_values("flight_id")
    manifest = assign_partitions(metadata)
    values = frame.pivot(index="flight_id", columns="feature", values="value").reindex(columns=FEATURES)
    flags = frame.pivot(index="flight_id", columns="feature", values="eligible_for_analysis").reindex(columns=FEATURES)
    baseline = flags[BASELINE_FEATURES].all(axis=1)
    positive = (
        flags["E1 RPM__mean"] & np.isfinite(values["E1 RPM__max"])
        & values["E1 RPM__max"].gt(0)
    )
    diagnostics = pd.DataFrame({
        "baseline_core16_eligible": baseline,
        "positive_rpm_sensitivity_eligible": positive,
        "baseline_core16_oat_eligible": baseline & flags["OAT__mean"],
        "all92_eligible": flags.all(axis=1),
    })
    quality_columns = flags.rename(columns=lambda name: "eligible__" + name)
    wide = metadata.set_index("flight_id").join(
        [diagnostics, values, quality_columns], validate="one_to_one"
    ).reset_index()
    exclusions = metadata.set_index("flight_id").loc[~baseline].copy()
    exclusions["failed_baseline_features"] = [
        "; ".join(flags.columns[flags.columns.isin(BASELINE_FEATURES) & ~flags.loc[flight_id]])
        for flight_id in exclusions.index
    ]
    exclusions["reason"] = "One or more baseline features undefined or below 90% finite coverage"
    exclusions = exclusions.reset_index()
    if set(wide.flight_id) != set(manifest.flight_id) or wide.flight_id.duplicated().any():
        raise AssertionError("Wide table and split manifest do not reconcile.")
    if len(wide) * len(FEATURES) != len(frame):
        raise AssertionError("Long/wide counts do not reconcile.")
    # No operation above averages, replaces, or normalizes any saved feature value.
    actual = wide.set_index("flight_id")[FEATURES].sort_index()
    pd.testing.assert_frame_equal(actual, values.sort_index(), check_names=False)
    return wide, manifest, exclusions


def summary_for(wide, manifest):
    joined = wide.merge(manifest[["flight_id", "partition"]], on="flight_id", validate="one_to_one")
    summaries = []
    for (category, partition, timing), group in joined.groupby(
        ["maintenance_label", "partition", "before_after"], sort=True
    ):
        summaries.append({
            "maintenance_label": category, "partition": partition, "before_after": timing,
            "candidate_associations": len(group),
            "baseline_eligible": int(group.baseline_core16_eligible.sum()),
            "positive_rpm_baseline_eligible": int((group.baseline_core16_eligible & group.positive_rpm_sensitivity_eligible).sum()),
        })
    return summaries


def main():
    source = ROOT / "reports/focused_three_category_features.csv"
    output = ROOT / "data/derived/focused_modeling_v1"
    if output.exists():
        raise FileExistsError("Prepared dataset already exists; never regenerate a split silently.")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    frame = pd.read_csv(source, na_values=["NULL"], float_precision="round_trip")
    wide, manifest, exclusions = prepare(frame)
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
        raise ValueError("Source changed during preparation.")
    summary = {
        "source": str(source.relative_to(ROOT)), "source_sha256": source_hash,
        "long_records": len(frame), "associations": len(wide),
        "feature_count": len(FEATURES),
        "baseline_eligible": int(wide.baseline_core16_eligible.sum()),
        "baseline_excluded": len(exclusions),
        "undefined_feature_values": int(frame.value.isna().sum()),
        "ineligible_feature_records": int((~frame.eligible_for_analysis).sum()),
        "partition_counts": manifest.partition.value_counts().to_dict(),
        "seed": SEED, "holdout_fraction_requested": HOLDOUT_FRACTION,
        "split_method": "SHA256 ID ranking within category and before/after; ceil(20% of each stratum), assigned before feature-eligibility filtering.",
        "baseline_predictor_allowlist": BASELINE_FEATURES,
        "all_saved_sensor_features": FEATURES,
        "target": {"column": "target_pre_maintenance", "before": 1, "after": 0},
        "baseline_row_filter": "baseline_core16_eligible is True",
        "sensitivity_row_filter": "baseline_core16_eligible AND positive_rpm_sensitivity_eligible",
        "category_partition_timing_counts": summary_for(wide, manifest),
        "fitted_models": 0, "imputation": False, "balancing": False,
        "evaluation_scores_computed": False,
        "limitations": [
            "Association-level split, not aircraft/event-disjoint or chronological validation.",
            "No exact repeated complete recordings were found by the preceding raw-source audit; partial overlap and shared aircraft/events remain unresolved.",
            "Earlier EDA used the full source. This is a prospective lock for subsequent fitting, not a wholly unseen confirmatory dataset.",
            "Recording-row count is not verified airborne duration.",
        ],
    }
    output.mkdir(parents=False, exist_ok=False)
    wide.to_csv(output / "associations_wide.csv", index=False, mode="x")
    manifest.to_csv(output / "split_manifest.csv", index=False, mode="x")
    exclusions.to_csv(output / "baseline_exclusions.csv", index=False, mode="x")
    with (output / "preparation_summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    instructions = """# Focused modeling preparation v1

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
"""
    with (output / "README.md").open("x", encoding="utf-8") as handle:
        handle.write(instructions)
    for name in ["associations_wide.csv", "split_manifest.csv", "baseline_exclusions.csv"]:
        saved = pd.read_csv(output / name, float_precision="round_trip")
        expected = {"associations_wide.csv": wide, "split_manifest.csv": manifest, "baseline_exclusions.csv": exclusions}[name]
        pd.testing.assert_frame_equal(saved, expected, check_dtype=False, check_exact=True)
    print("Focused modeling preparation completed; saved CSV round-trip checks passed.")
    print("Associations:", len(wide), "Baseline eligible:", summary["baseline_eligible"])
    print("Candidate partition counts:", summary["partition_counts"])
    print(pd.DataFrame(summary["category_partition_timing_counts"]).to_string(index=False))
    print("Saved:", output)
    print("No fitting, scaling, imputation, balancing or evaluation was performed.")


if __name__ == "__main__":
    main()
